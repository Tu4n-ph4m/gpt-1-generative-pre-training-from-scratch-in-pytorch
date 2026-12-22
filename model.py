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
        Q, K, V = self.c_attn(x).chunk(3, dim = -1)

        B,T, D = Q.shape
        H = self.n_heads
        d_head = D // H

        Q = Q.reshape(B,T,H,d_head)
        K = K.reshape(B,T,H,d_head)
        V = V.reshape(B,T,H,d_head)

        Q = Q.permute(0,2,1,3) #B,H,T,d_head
        K = K.permute(0,2,1,3)
        V = V.permute(0,2,1,3)

        scores = Q @ K.permute(0,1,3,2)/math.sqrt(d_head) #B,H,T,T

        mask = torch.triu(torch.full((T,T), -math.inf, device = x.device), diagonal = 1)
        masked_scores = scores + mask
        attn_weights = torch.softmax(masked_scores, dim = -1)
        dropout_weights = self.attn_drop(attn_weights)
        head_outputs = dropout_weights @ V #B,H,T,d

        head_outputs = head_outputs.permute(0,2,1,3).reshape(B,T,D)

        outputs = self.c_proj(head_outputs)
        return self.resid_drop(outputs)




    def forward(self, x):
        h = self.ln_1(self.attention(x) + x)
        linear_h = self.c_fc(h)
        gelu_h = F.gelu(linear_h)
        out_h = self.c_out(gelu_h)
        out_h = self.resid_drop(out_h)
        out_h = self.ln_2(h+out_h)
        return out_h

