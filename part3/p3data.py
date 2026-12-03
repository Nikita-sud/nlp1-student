"""SST-2 data and the sentence-grouped folds of P1/P2 (same code, same seeds -> identical folds), as indices.

Phrase i of the SST-2 train split is in validation fold f of seed s iff i in FOLDS[s][f]. IS_SENTENCE[i]: phrase i is a
full sentence (not part of a longer train text).
"""
import random
from functools import lru_cache

import numpy as np
from datasets import load_dataset

SEEDS = [0, 1, 2]
K = 5


def sentence_groups(texts):
    """copied from p1_group42.ipynb (section 5a) / p2_group42.ipynb"""
    groups = [None] * len(texts)
    span_to_group = {}
    for i in sorted(range(len(texts)), key=lambda i: -len(texts[i].split())):
        words = texts[i].split()
        if ' '.join(words) in span_to_group:
            groups[i] = span_to_group[' '.join(words)]
        else:
            groups[i] = i
            for a in range(len(words)):
                for b in range(a + 1, len(words) + 1):
                    span_to_group.setdefault(' '.join(words[a:b]), i)
    return groups


def grouped_folds(groups, k, seed):
    """Same partition as grouped_cross_validation_split in p2_group42.ipynb, returned as lists of indices."""
    phrases_of = {}
    for i, g in enumerate(groups):
        phrases_of.setdefault(g, []).append(i)
    group_ids = list(phrases_of)
    random.seed(seed)
    random.shuffle(group_ids)
    return [[i for g in part for i in phrases_of[g]] for part in np.array_split(group_ids, k)]


@lru_cache(None)
def data():
    ds = load_dataset("stanfordnlp/sst2")
    train = list(zip(ds["train"]["sentence"], ds["train"]["label"]))
    heldout = list(zip(ds["validation"]["sentence"], ds["validation"]["label"]))
    groups = sentence_groups([t for t, _ in train])
    folds = {s: grouped_folds(groups, K, s) for s in SEEDS}
    is_sentence = np.array([g == i for i, g in enumerate(groups)])
    return train, heldout, groups, folds, is_sentence


def training_ids(folds, seed, fold):
    return [i for f in range(K) if f != fold for i in folds[seed][f]]
