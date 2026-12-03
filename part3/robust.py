"""Robustness tests for P3 (question 4). Usage: python robust.py data | llm | p2

Test sets (binary sentiment, label 0 = negative, 1 = positive), in results/p3_group42/robust/sets/:
  heldout   the 872 SST-2 validation sentences (reference).
  imdb      1,000 IMDb test reviews (500 per class, seed 0): same domain (movies), but user reviews instead of critics'
            snippets, informal, much longer. Reviews over 256 tokens keep their first and last 128 tokens (the verdict
            is often at the end).
  yelp      1,000 Yelp-polarity test reviews of at most 40 words, English only (500 per class): another domain
            (restaurants, shops, services) at a length close to SST sentences, so domain is not confounded with length.
            Label mapping of the dataset (Zhang et al., 2015): 1-2 stars negative, 3-4 stars positive.
  para_bt   the held-out sentences paraphrased by back-translation (pivot through German, Marian opus-mt en-de / de-en,
            beam 4): a paraphraser that is not an LLM and not related to the classifiers.
  para_llm  the held-out sentences paraphrased by Qwen2.5-1.5B-Instruct (greedy, no repetition penalty). Same family as
            the Qwen classifiers: reported, but with that caveat.
  typo10/20 the held-out sentences with one character typo in 10% / 20% of the words of >= 4 letters (about 5% / 10%
            of all tokens): swap of two neighbouring letters, deletion, insertion of a keyboard neighbour of the next
            letter, or substitution by a keyboard neighbour.
Every text is put in SST format (lowercased, Penn-Treebank tokenised): this is the format all systems were trained or
prompted on, so only the content changes. Paraphrasers get the detokenised sentence as input.

Systems: Qwen-0.5B 0-shot / k=4 (3 demo draws) / LoRA (the 3 final adapters of run_p3.H), Qwen-1.5B 0-shot / k=4,
0-shot with a domain-neutral instruction on the OOD sets, P2 lstm_ft / pool_ft (3 seeds each, p2wrap).
Outputs: results/p3_group42/robust/{set}__{system}.json (unrounded log-probs per run, and the configuration).
"""
import re
import sys
import json
import time
import random
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "results" / "p3_group42" / "robust"
SETS = OUT / "sets"
SETS.mkdir(parents=True, exist_ok=True)

KEYBOARD = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]


def unescape(text):
    """Yelp-polarity stores escapes literally: \\n, \\r, \\" (often doubled: \\""), \\u00e9."""
    text = text.replace('\\""', '"').replace('\\"', '"').replace("\\n", " ").replace("\\r", " ")
    text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), text)
    return text.replace("\\\\", "\\")


def sstify(text):
    """Raw text -> SST format: escapes and html breaks removed, lowercased, Penn-Treebank tokenised."""
    from nltk import sent_tokenize
    from nltk.tokenize import TreebankWordTokenizer
    text = re.sub(r"<br\s*/?>", " ", unescape(text))
    text = re.sub(r"\s+", " ", text).strip()
    tb = TreebankWordTokenizer()
    # every SST-2 text ends with a space; keep that, or the tokenisation of the prompt end differs ("." + "\n")
    return " ".join(w for sent in sent_tokenize(text.lower()) for w in tb.tokenize(sent)) + " "


def neighbours(ch):
    for row in KEYBOARD:
        i = row.find(ch)
        if i >= 0:
            return [row[j] for j in (i - 1, i + 1) if 0 <= j < len(row)]
    return []


def typo(word, rng):
    i = rng.randrange(len(word))
    op = rng.choice(["swap", "delete", "insert", "substitute"])
    if op == "swap" and i < len(word) - 1:
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if op == "delete":
        return word[:i] + word[i + 1:]
    if op == "insert":   # a keyboard neighbour of the next letter, typed too early ("thw" -> "thqw")
        nb = neighbours(word[i]) or list("aeiou")
        return word[:i] + rng.choice(nb) + word[i:]
    nb = neighbours(word[i])
    if nb:
        return word[:i] + rng.choice(nb) + word[i + 1:]
    return word[:i] + word[i + 1:]


def add_typos(text, rate, seed):
    rng = random.Random(f"{seed}-{text}")
    out = []
    for w in text.split():
        out.append(typo(w, rng) if w.isalpha() and len(w) >= 4 and rng.random() < rate else w)
    return " ".join(out) + " "   # SST format: trailing space, as the original


def balanced(pairs, n_per_class, seed):
    rng = random.Random(seed)
    out = []
    for y in (0, 1):
        out += rng.sample([p for p in pairs if p[1] == y], n_per_class)
    rng.shuffle(out)
    return out


def save_set(name, items, info):
    json.dump({"name": name, "info": info, "items": items}, open(SETS / f"{name}.json", "w"), indent=0)
    print(f"{name}: {len(items)} items, {np.mean([len(x['text'].split()) for x in items]):.1f} words on average", flush=True)


def load_set(name):
    return json.load(open(SETS / f"{name}.json"))["items"]


def is_english(text):
    """False if the text has at least 2 stopwords of French, German, Spanish or Italian (that are not English
    stopwords) and more of them than English stopwords. Telegraphic English ("good food . slow service .") passes."""
    from nltk.corpus import stopwords
    en = set(stopwords.words("english"))
    toks = text.split()
    n_en = sum(w in en for w in toks)
    for lang in ("french", "german", "spanish", "italian"):
        other = set(stopwords.words(lang)) - en
        n = sum(w in other for w in toks)
        if n >= 2 and n > n_en:
            return False
    return True


def head_tail(tokens, n=128):
    return tokens if len(tokens) <= 2 * n else tokens[:n] + ["..."] + tokens[-n:]


def detok(text):
    """SST format -> plain sentence for the paraphrasers."""
    from nltk.tokenize.treebank import TreebankWordDetokenizer
    t = TreebankWordDetokenizer().detokenize(text.split())
    return t[:1].upper() + t[1:]


PARA_SYSTEM = ("Rewrite the following sentence from a movie review in your own words. Keep exactly the same meaning "
               "and the same opinion (positive or negative). Do not add or remove information. Output only the "
               "rewritten sentence.")


def make_data():
    from datasets import load_dataset
    import p3data as D
    _, heldout, *_ = D.data()
    if not (SETS / "heldout.json").exists():
        save_set("heldout", [{"text": t, "label": y} for t, y in heldout], "the 872 SST-2 validation sentences")
    if not (SETS / "imdb.json").exists():
        ds = load_dataset("stanfordnlp/imdb", split="test")
        pairs = list(zip(ds["text"], ds["label"]))
        items = []
        for t, y in balanced(pairs, 500, 0):
            toks = sstify(t).split()
            items.append({"text": " ".join(head_tail(toks)) + " ", "label": y, "tokens": len(toks), "cut": len(toks) > 256})
        save_set("imdb", items, "IMDb test, 500 per class, seed 0; > 256 tokens: first and last 128 tokens")
    if not (SETS / "yelp.json").exists():
        ds = load_dataset("fancyzhx/yelp_polarity", split="test")
        short = [(sstify(t), y) for t, y in zip(ds["text"], ds["label"]) if len(t.split()) <= 40]
        pairs = [(t, y) for t, y in short if is_english(t)]
        items = [{"text": t, "label": y} for t, y in balanced(pairs, 500, 0)]
        save_set("yelp", items, f"Yelp polarity test, <= 40 words: {len(short)}, of which English: {len(pairs)}; "
                                "500 per class, seed 0")
    if not (SETS / "typo_sent.json").exists():
        from nltk.corpus import opinion_lexicon
        lex = set(opinion_lexicon.positive()) | set(opinion_lexicon.negative())
        items = []
        for t, y in heldout:
            rng = random.Random(f"sent-{t}")
            words = t.split()
            new = [typo(w, rng) if w in lex and len(w) >= 4 else w for w in words]
            items.append({"text": " ".join(new) + " ", "label": y, "orig": t,
                          "n_typos": sum(a != b for a, b in zip(words, new))})
        save_set("typo_sent", items, "held-out with a typo in every opinion-lexicon word (Hu & Liu) of >= 4 letters")
    for rate in (0.1, 0.2):
        name = f"typo{int(rate * 100)}"
        if not (SETS / f"{name}.json").exists():
            items = [{"text": add_typos(t, rate, 0), "label": y, "orig": t} for t, y in heldout]
            save_set(name, items, f"held-out with a typo in {rate:.0%} of the words with >= 4 letters")
    texts = [t for t, _ in heldout]
    import os
    if os.environ.get("NO_PARA"):   # build only the sets that need no model
        return
    if not (SETS / "para_bt.json").exists():
        from transformers import MarianMTModel, MarianTokenizer
        import torch
        dev = "mps" if torch.backends.mps.is_available() else "cpu"

        def translate(src, mid):
            tk = MarianTokenizer.from_pretrained(mid)
            m = MarianMTModel.from_pretrained(mid).to(dev).eval()
            out = []
            for i in range(0, len(src), 32):
                enc = tk(src[i:i + 32], return_tensors="pt", padding=True, truncation=True).to(dev)
                with torch.inference_mode():
                    gen = m.generate(**enc, num_beams=4, max_new_tokens=128)
                out += tk.batch_decode(gen, skip_special_tokens=True)
            return out
        de = translate([detok(t) for t in texts], "Helsinki-NLP/opus-mt-en-de")
        en = translate(de, "Helsinki-NLP/opus-mt-de-en")
        items = [{"text": sstify(e), "label": y, "orig": t, "german": g, "raw": e}
                 for (t, y), g, e in zip(heldout, de, en)]
        save_set("para_bt", items, "held-out back-translated en -> de -> en (Marian opus-mt, beam 4)")
    if not (SETS / "para_llm.json").exists():
        import llmlib as L
        tok, model = L.load("qwen-1.5b")
        prompt = L.Prompt(system=PARA_SYSTEM, template="{text}")
        _, raw = L.generate(tok, model, prompt, [detok(t) for t in texts], batch_size=32, max_new_tokens=96)

        def first_sentence(r):
            lines = [l.strip() for l in r.strip().split("\n") if l.strip()]
            if len(lines) > 1 and lines[0].endswith(":"):   # "Here's a rewritten version:" preamble
                lines = lines[1:]
            t = lines[0] if lines else ""
            return t[1:-1] if len(t) > 1 and t[0] == t[-1] == '"' else t
        items = [{"text": sstify(first_sentence(r)), "label": y, "orig": t, "raw": r}
                 for (t, y), r in zip(heldout, raw)]
        print("empty paraphrases:", sum(not x["text"].strip() for x in items))
        save_set("para_llm", items, "held-out paraphrased by Qwen2.5-1.5B-Instruct (greedy, no repetition penalty)")


ALL_SETS = ["heldout", "imdb", "yelp", "para_bt", "para_llm", "typo10", "typo20", "typo_sent"]
OOD_SETS = ["imdb", "yelp"]


def set_hash(items):
    import hashlib
    return hashlib.sha1("\n".join(x["text"] for x in items).encode()).hexdigest()[:12]


def _cached(out, signature):
    if out.exists():
        old = json.load(open(out))
        assert old.get("signature") == json.loads(json.dumps(signature)), f"{out}: other configuration; delete to rerun"
        return True
    return False


def run_llm():
    import torch
    import llmlib as L
    import p3data as D
    import run_p3 as R
    train, _, _, _, is_sentence = D.data()
    demos = lambda s: L.sample_demos(train, R.BEST_K, seed=s, is_sentence=is_sentence)
    lora = lambda s: str(R.LORA_DIR / "final" / f"seed-{s}" / "adapter")
    # (name, model, adapter_fn, prompt_fn, seeds, sets); grouped by model so that each model is loaded once
    systems = [
        ("qwen0.5b_0shot", "qwen-0.5b", None, lambda s: R.P(R.BEST_SYS), [0], ALL_SETS),
        ("qwen0.5b_0shot_neutral", "qwen-0.5b", None, lambda s: R.P("neutral"), [0], OOD_SETS),
        ("qwen0.5b_0shot_para1", "qwen-0.5b", None, lambda s: R.P("base_para1"), [0], ["heldout"]),
        ("qwen0.5b_0shot_para2", "qwen-0.5b", None, lambda s: R.P("base_para2"), [0], ["heldout"]),
        ("qwen0.5b_k4", "qwen-0.5b", None, lambda s: R.P(R.BEST_SYS, demos=demos(s)), [0, 1, 2], ALL_SETS),
        ("lora", "qwen-0.5b", lora, lambda s: R.P("base"), [0, 1, 2], ALL_SETS),
        # is the fine-tuned model brittle to the exact instruction it was trained with?
        ("lora_para1", "qwen-0.5b", lora, lambda s: R.P("base_para1"), [0, 1, 2], ["heldout"]),
        ("lora_para2", "qwen-0.5b", lora, lambda s: R.P("base_para2"), [0, 1, 2], ["heldout"]),
        # does it use the instruction at all? a generic system prompt, and an inverted instruction
        ("qwen0.5b_0shot_assistant", "qwen-0.5b", None, lambda s: R.P("assistant"), [0], ["heldout"]),
        ("qwen0.5b_0shot_inverted", "qwen-0.5b", None, lambda s: R.P("inverted"), [0], ["heldout"]),
        ("lora_assistant", "qwen-0.5b", lora, lambda s: R.P("assistant"), [0, 1, 2], ["heldout"]),
        ("lora_inverted", "qwen-0.5b", lora, lambda s: R.P("inverted"), [0, 1, 2], ["heldout"]),
        ("qwen1.5b_0shot", "qwen-1.5b", None, lambda s: R.P(R.BEST_SYS), [0], ALL_SETS),
        ("qwen1.5b_0shot_neutral", "qwen-1.5b", None, lambda s: R.P("neutral"), [0], OOD_SETS),
        ("qwen1.5b_k4", "qwen-1.5b", None, lambda s: R.P(R.BEST_SYS, demos=demos(s)), [0, 1, 2], ALL_SETS),
    ]
    for name, model, adapter_fn, prompt_fn, seeds, sets in systems:
        for s in seeds:
            adapter = adapter_fn(s) if adapter_fn else None
            if adapter is not None:
                assert json.load(open(Path(adapter).parent / "info.json"))["config"] == \
                    {k: (list(v) if isinstance(v, tuple) else v) for k, v in R.B2_CFG.items()}
            for st in sets:
                out = OUT / f"{st}__{name}__seed{s}.json"
                signature = {"model": model, "adapter": adapter, "prompt": repr(prompt_fn(s)), "set": st,
                             "set_hash": set_hash(load_set(st))}
                if _cached(out, signature):
                    continue
                items = load_set(st)
                tok, m = R.get_model(model, adapter)
                texts = [x["text"] for x in items]
                n_tokens = sum(len(tok(L.render(tok, prompt_fn(s), t), add_special_tokens=False)["input_ids"]) for t in texts)
                if L.device() == "mps":
                    torch.mps.synchronize()
                t0 = time.time()
                lp, mass = L.score(tok, m, prompt_fn(s), texts, max_tokens=8192)
                if L.device() == "mps":
                    torch.mps.synchronize()
                elapsed = time.time() - t0
                gold = np.array([x["label"] for x in items])
                acc = float((lp.argmax(1) == gold).mean())
                json.dump({"set": st, "system": name, "seed": s, "signature": signature, "acc": acc,
                           "time_s": elapsed, "n_items": len(texts), "n_prompt_tokens": n_tokens, "device": L.device(),
                           "logp": lp.astype(float).tolist(), "mass": mass.astype(float).tolist()}, open(out, "w"))
                print(f"{st:9s} {name:24s} seed {s} acc {acc:.4f}", flush=True)


def run_p2():
    import torch
    import p2wrap
    torch.set_num_threads(4)
    p2 = p2wrap.P2Systems()
    for name in ["lstm_ft", "pool_ft"]:
        for st in ALL_SETS:
            items = load_set(st)
            texts = [x["text"] for x in items]
            gold = np.array([x["label"] for x in items])
            for s in [0, 1, 2]:
                out = OUT / f"{st}__p2_{name}__seed{s}.json"
                signature = {"model": f"P2 {name}", "seed": s, "set": st, "set_hash": set_hash(items)}
                if _cached(out, signature):
                    continue
                lp, n_new, unk, elapsed = p2.predict(name, s, texts)   # elapsed: inference only, CPU
                acc = float((lp.argmax(1) == gold).mean())
                json.dump({"set": st, "system": f"p2_{name}", "seed": s, "signature": signature, "acc": acc,
                           "time_s": elapsed, "n_items": len(texts), "device": "cpu",
                           "logp": lp.astype(float).tolist(), "new_words": n_new, "unk_share": unk}, open(out, "w"))
                print(f"{st:9s} p2_{name:21s} seed {s} acc {acc:.4f}, {n_new} words added, {unk:.3f} of tokens <unk>",
                      flush=True)


if __name__ == "__main__":
    {"data": make_data, "llm": run_llm, "p2": run_p2}[sys.argv[1]]()
