"""
GPT-1: Generative Pre-Training from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - learn_bpe
from collections import Counter

def learn_bpe(word_counts, n_merges):

    # Step 1: Split words into characters
    vocab = {
        tuple(word) + ("</w>",): count
        for word, count in word_counts.items()
    }

    merges = []

    for _ in range(n_merges):

        # Step 2: Count adjacent pairs
        pair_counts = Counter()

        for symbols, count in vocab.items():
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                pair_counts[pair] += count

        if not pair_counts:
            break

        # Step 3: Find most frequent pair
        # Break ties alphabetically
        best_pair = min(
            pair_counts,
            key=lambda p: (-pair_counts[p], p)
        )

        merges.append(best_pair)

        # Step 4: Merge the pair in every word
        new_vocab = {}

        for symbols, count in vocab.items():
            new_symbols = []
            i = 0

            while i < len(symbols):

                if symbols[i:i + 2] == best_pair:
                    new_symbols.append(
                        symbols[i] + symbols[i + 1]
                    )
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1

            new_vocab[tuple(new_symbols)] = count

        # Step 5: Update vocabulary
        vocab = new_vocab

    return merges

# Step 2 - BPETokenizer
class BPETokenizer:
    def __init__(self, merges, alphabet, specials=("<eos>",)):

        # Build vocabulary
        self.tokens = (
            list(alphabet)
            + ["</w>"]
            + [left + right for left, right in merges]
            + list(specials)
        )

        # Token -> integer ID
        self.ids = {
            token: i for i, token in enumerate(self.tokens)
        }

        # Merge pair -> priority
        self.ranks = {
            pair: i for i, pair in enumerate(merges)
        }

        # Store previously encoded words
        self.cache = {}

    def __len__(self):
        return len(self.tokens)

    def encode_word(self, word):

        # Return cached result
        if word in self.cache:
            return self.cache[word]

        # Split into known characters
        symbols = [c for c in word if c in self.ids]

        if not symbols:
            self.cache[word] = []
            return []

        symbols.append("</w>")

        while len(symbols) > 1:

            best_rank = float("inf")
            best_idx = None

            # Find adjacent pair with lowest rank
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])

                if pair in self.ranks:
                    rank = self.ranks[pair]

                    if rank < best_rank:
                        best_rank = rank
                        best_idx = i

            # No more valid merges
            if best_idx is None:
                break

            # Merge the selected pair
            i = best_idx
            symbols[i:i + 2] = [symbols[i] + symbols[i + 1]]

        self.cache[word] = symbols

        return symbols

    def encode(self, text):
        ids = []

        for word in split_words(text):
            symbols = self.encode_word(word)

            for symbol in symbols:
                ids.append(self.ids[symbol])

        return ids

    def decode(self, ids):

        # Convert IDs back to tokens
        tokens = [self.tokens[i] for i in ids]

        # Join tokens and restore spaces
        text = "".join(tokens)
        text = text.replace("</w>", " ")

        return text.strip()

# Step 3 - Block
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    """x -> LN_1(x + masked multi-head attention(x)) -> LN_2(x1 + FFN(x1)), GELU in the FFN, dropout on both."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.c_attn = nn.Linear(d_model, 3*d_model)
        self.c_proj = nn.Linear(d_model, d_model)
        self.c_fc = nn.Linear(d_model, d_ff)
        self.c_out = nn.Linear(d_ff, d_model)

        self.ln_1 = nn.LayerNorm(d_model)
        self.ln_2 = nn.LayerNorm(d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def attention(self, x):
        """(B, T, d) -> (B, T, d): causal multi-head self-attention, then c_proj and resid_drop."""
        qkv = self.c_attn(x)
        Q, K, V = qkv.chunk(3,dim = -1) #B,T,d
        B, T, D = Q.shape
        H = self.n_heads
        d_heads = D//H
        Q = Q.reshape(B,T,H,d_heads).permute(0,2,1,3)
        K = K.reshape(B,T,H,d_heads).permute(0,2,1,3)
        V = V.reshape(B,T,H,d_heads).permute(0,2,1,3)

        scores = Q @ K.permute(0,1,3,2)/math.sqrt(d_heads)
        mask = torch.triu(torch.full((T,T),-math.inf), diagonal = 1)
        masked_scores = mask + scores
        attn_weights = F.softmax(masked_scores, dim = -1)
        dropped_attn_weights = self.attn_drop(attn_weights)

        h_outputs = (dropped_attn_weights @ V).permute(0,2,1,3).reshape(B,T,D)

        outputs = self.c_proj(h_outputs)

        return self.resid_drop(outputs)


    def forward(self, x):
        h = self.attention(x) + x
        norm_h = self.ln_1(h)
        ff_1 = self.c_fc(norm_h)
        gelu = F.gelu(ff_1)
        ff_2 = self.c_out(gelu)
        out = self.ln_2(norm_h + self.resid_drop(ff_2))

        return out

# Step 4 - GPT1
import torch
import torch.nn as nn


class GPT1(nn.Module):
    """h0 = W_e[idx] + W_p[0..T-1] -> dropout -> blocks -> logits = h @ W_e^T. Weights ~ N(0, 0.02^2)."""

    def __init__(self, vocab_size, n_ctx=64, d_model=64, n_layers=4, n_heads=4, d_ff=256, dropout=0.1):
        super().__init__()
        self.n_ctx = n_ctx
        self.tokens_embed = nn.Embedding(vocab_size, d_model)
        self.positions_embed = nn.Embedding(n_ctx, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            Block(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.apply(GPT1.init_weights)

    @staticmethod
    def init_weights(m): #m: individual modules 
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal(m.weight, mean =0.0, std = 0.02)

        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)
        

    def forward(self, idx):
        """(B, T) ids -> (logits (B, T, V), h (B, T, d))."""
        B, T = idx.shape

        if T > self.n_ctx:
            raise ValueError("Sequence exceeds context length")


        x = self.tokens_embed(idx)#ids to tokens
        positions = torch.arange(T, device = idx.device)
        pos_x = self.positions_embed.weight[:T,:]
        h = self.drop(x + pos_x)
        for block in self.blocks:
            h = block(h)
        
        logits = h @ self.tokens_embed.weight.T

        return logits, h

        




    def add_tokens(self, n):
        """Append n rows ~ N(0, 0.02^2) to the token embedding; return their ids."""
        old_weights = self.tokens_embed.weight
        V, D = old_weights.shape
        new_emb = nn.Embedding(V+n,D,
         device = old_weights.device,
        dtype = old_weights.dtype)

        with torch.no_grad():
            new_emb.weight[:V] = old_weights
            nn.init.normal_(new_emb.weight[V:], mean = 0, std = 0.02)
        
        self.tokens_embed = new_emb
        return list(range(V,V+n))

# Step 5 - lm_loss
import torch
import torch.nn.functional as F


def lm_loss(logits, idx, mask=None):
    """Mean of -log P(idx[:, t+1] | logits[:, t]) over predicted tokens (targets where mask[:, t+1] if a mask is given)."""
    B, T, V = logits.shape
    logits = logits[:,:-1,:].reshape(B*(T-1),V)
    targets = idx[:,1:].reshape(B*(T-1),)

    # log_probs =F.log_softmax(logits, dim = -1)
    # correct = torch.gather(log_probs, dim = -1, index = targets[...,None]).squeeze(-1)

    if mask is not None:
        mask = mask[:, 1:].reshape(-1)
        logits = logits[mask]
        targets = targets[mask]

    return F.cross_entropy(logits, targets)

# Step 6 - sample_batch
import torch


def sample_batch(stream, batch_size, n_ctx, generator=None):
    """(batch_size, n_ctx) contiguous windows of stream with random starts."""
    randoms = torch.randint(0,len(stream)-n_ctx+1, (batch_size,), generator = generator)
    batch = []
    for random in randoms:
        batch.append(stream[random:random+n_ctx])

    return torch.stack(batch)

# Step 7 - param_groups
def param_groups(modules, weight_decay=0.01):
    """[{params: weights with dim >= 2, weight_decay}, {params: biases and gains, weight_decay: 0.0}]."""
    decayed = []
    not_decayed = []
    for module in modules:
        for param in module.parameters():
            if param.ndim >= 2:
                decayed.append(param)
            else:
                not_decayed.append(param)
        
    return {"params": decayed,"weight_decay": weight_decay}, {"params": not_decayed, "weight_decay":0.0}

# Step 8 - lr_at
import math


def lr_at(step, total, max_lr, warmup, schedule="cosine"):
    """Linear warm-up over `warmup` steps, then cosine (or linear) decay to 0 at `total`."""
    if step < warmup:
        p = max_lr*(step+1)/warmup
        return p
    p = (step-warmup)/max(1,total - warmup)
    
    if schedule == "cosine":
        return max_lr*0.5*(1+math.cos(math.pi*p))
    else:
        return max_lr*(1-p)

# Step 9 - pretrain
import torch


def pretrain(model, stream, n_steps, batch_size, max_lr, warmup, weight_decay=0.01, generator=None, callback=None):
    """AdamW + warm-up/cosine schedule on lm_loss of random windows; returns the list of losses."""
    
    optimizer = torch.optim.AdamW(param_groups([model], weight_decay = weight_decay), lr = max_lr)
    model.train()
    losses = []
    for t in range(n_steps):
        lr = lr_at(t, n_steps, max_lr, warmup, "cosine")
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr 
        idx = sample_batch(stream, batch_size, model.n_ctx, generator)
        logits = model(idx)[0]
        loss = lm_loss(logits, idx).float()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())


        if callback is not None:
            callback(t+1, model)
            model.train()
    return losses

