"""The final P2 systems (lstm_ft, pool_ft; retrained on all of train, 3 seeds) applied to new texts.

The P2 tokenizer and embedding table are rebuilt exactly as in p2_group42.ipynb (checked against the saved vocab.json).
Both systems use *frozen* fastText embeddings, so a word that was not in the P2 table can get its fastText vector
without changing anything the model learnt: we append rows for the new words (old rows keep their index). Words without
a fastText vector map to <unk>, as in P2.
"""
import sys
import json
from pathlib import Path

import numpy as np
import torch
from nltk.corpus import stopwords

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import part2  # noqa: E402
import p3data as D  # noqa: E402

P2 = HERE.parent / "part2"
FINAL = P2 / "results" / "p2_group42" / "final"

# --- copied from p2_group42.ipynb (cells b02fa054, e9dd63bf) ---
NORMALISE = {"n't": "not", "ca": "can", "wo": "will", "``": '"', "''": '"', "`": "'"}
KEEP = {"not", "no", "nor", "never", "but", "very", "too", "only", "against", "few", "more", "most", "less", "least"}
POOL_STOP = set(stopwords.words("english")) - KEEP


class SST2Tokenizer(part2.clslib.Tokenizer):
    def __init__(self, vocab, known, normalise=True, split_hyphens=True, pool=False, stop=None):
        self.vocab = vocab
        self.stop = POOL_STOP if stop is None else stop
        self.normalise, self.split_hyphens, self.pool = normalise, split_hyphens, pool
        self.known = known

    def tokens(self, text):
        words = text.split()
        if self.normalise:
            words = [NORMALISE[w] if w in NORMALISE and (w not in ("ca", "wo") or words[i + 1:i + 2] == ["n't"]) else w
                     for i, w in enumerate(words)]
        out = []
        for w in words:
            if self.split_hyphens and '-' in w.strip('-') and w not in self.known and all(p in self.known for p in w.split('-') if p):
                out += [p for part in w.split('-') for p in (part, '-') if p][:-1]
            else:
                out.append(w)
        if self.pool:
            out = [w for w in out if any(ch.isalnum() for ch in w) and w not in self.stop]
        return out

    def ids(self, text):
        ids = [self.vocab.index(t) for t in self.tokens(text)]
        return ids or [self.vocab.default_index]


class SmallEmbeddings:
    def __init__(self, full, words, own_rows=()):
        keep = [w for w in sorted(set(words)) if w in full.vocab and w not in (full.pad_token, full.unk_token)]
        extra = sorted(set(own_rows) - set(keep) - {full.pad_token, full.unk_token})
        self.pad_token, self.unk_token = full.pad_token, full.unk_token
        self.words = [self.pad_token, self.unk_token] + keep + extra
        self.vocab = part2.clslib.Vocabulary(self.words, default=self.unk_token, frozen=True)
        rows = [full.vocab.index(w) for w in [self.pad_token, self.unk_token] + keep] + [full.vocab.default_index] * len(extra)
        self.vectors = full.vectors[rows]
        self.num_dims = full.num_dims
# --- end of copy ---


class P2Systems:
    """p2 = P2Systems(); logp = p2.predict('lstm_ft', seed, texts)  (texts in SST format: lowercased, PTB-tokenised)"""

    def __init__(self):
        self.full = part2.clslib.PretrainedEmbeddings(str(P2 / "wiki-news-300d-1M.vec.zip"), 300, skip_first_line=True)
        train, heldout, *_ = D.data()
        tok0 = SST2Tokenizer(None, self.full.vocab)
        train_words = {w for t, _ in train for w in tok0.tokens(t)}
        all_words = train_words | {w for t, _ in heldout for w in tok0.tokens(t)}
        self.emb = SmallEmbeddings(self.full, all_words, own_rows=train_words)
        saved = json.load(open(P2 / "results" / "p2_group42" / "lstm_ft" / "vocab.json"))
        assert saved == self.emb.words, "rebuilt P2 table differs from the saved vocab.json"
        self.n_old = len(self.emb.words)

    def extended(self, texts):
        """Embedding table + tokenizers covering `texts`: old rows unchanged, new words with a fastText vector appended."""
        tok0 = SST2Tokenizer(None, self.full.vocab)
        new = sorted({w for t in texts for w in tok0.tokens(t)} - set(self.emb.words))
        new = [w for w in new if w in self.full.vocab]
        words = self.emb.words + new
        vocab = part2.clslib.Vocabulary(words, default=self.emb.unk_token, frozen=True)
        vectors = np.vstack([self.emb.vectors, self.full.vectors[[self.full.vocab.index(w) for w in new]]]) if new else self.emb.vectors
        return vocab, vectors, len(new)

    def predict(self, name, seed, texts, batch_size=256):
        vocab, vectors, n_new = self.extended(texts)
        tok = SST2Tokenizer(vocab, self.full.vocab, pool=name.startswith("pool"))
        path = FINAL / name / f"seed-{seed}"
        args = json.load(open(f"{path}.json"))
        state = torch.load(f"{path}.pt", map_location="cpu")
        mat = torch.tensor(vectors, dtype=torch.float32)
        enc_cls = part2.clslib.LSTMEncoder if args["enc_type"] == "lstm" else part2.clslib.EmbedAndPoolEncoder
        model = part2.clslib.SoftmaxRegressor(encoder=enc_cls(embedding_matrix=mat, **args["enc_kwargs"]),
                                              **args["regressor_kwargs"])
        key = "encoder.embedding.weight"
        assert torch.allclose(state[key], mat[:self.n_old]), "old embedding rows changed"
        state[key] = mat
        model.load_state_dict(state)
        import time
        t0 = time.time()
        logp = np.asarray(part2.experiment.predict_logprobs(model, tok, texts, batch_size, "cpu"))
        t_pred = time.time() - t0   # inference only (tokenisation + forward), CPU
        toks = [t for x in texts for t in tok.tokens(x)]
        unk = float(np.mean([vocab.index(t) == vocab.default_index for t in toks])) if toks else 0.0
        return logp, n_new, unk, t_pred   # unk: share of the tokens seen as <unk> (after extending the table)
