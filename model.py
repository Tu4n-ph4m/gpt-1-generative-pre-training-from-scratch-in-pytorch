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

