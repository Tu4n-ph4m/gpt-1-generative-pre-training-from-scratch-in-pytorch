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

