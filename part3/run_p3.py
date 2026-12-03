"""Project 3 experiments (group 42). Usage: python run_p3.py GROUP [GROUP ...]   (groups: see EXPERIMENTS below)

Every system is scored on the validation folds of the P1/P2 sentence-grouped CV (p3data). Outputs:
  p3_scores/{name}.json            fold accuracies in the P1/P2 format: one entry per seed with "accuracies"
                                   (all phrases of the fold; only for level="all") and "sentence_accuracies"
  results/p3_group42/{name}.json   per seed/fold: validation ids, log-probs over the labels, verbaliser mass,
                                   (generation: raw answers), config and timing.     (not tracked in git)
Existing results are skipped; delete the files to rerun.

Exploration runs use the seed-0 folds and full sentences only (6,885 sentences, ~20 s per 0-shot config); the final
systems run on all 3 seeds and on all phrases, so they can be compared with P1 and P2 fold by fold.
"""
import sys
import json
import time
from pathlib import Path

import numpy as np
import torch

import llmlib as L
import p3data as D

HERE = Path(__file__).parent
RESULTS = HERE / "results" / "p3_group42"
SCORES = HERE / "p3_scores"
RESULTS.mkdir(parents=True, exist_ok=True)
SCORES.mkdir(exist_ok=True)

_models = {}


def get_model(name, adapter=None):
    key = (name, adapter)
    if key not in _models:
        for k in list(_models):   # keep at most one model in memory
            del _models[k]
        if L.device() == "mps":
            torch.mps.empty_cache()
        _models[key] = L.load(name, adapter)
    return _models[key]


# ------------------------------------------------------------------------------------------------------- prompts
SYS = {
    # the tutorial's style, with letters
    "letters": "You are a bot that classifies the sentiment of a sentence from a movie review. "
               "The options are: (A) negative, (B) positive. Just respond with the letter of the option (A/B).",
    "letters_swapped": "You are a bot that classifies the sentiment of a sentence from a movie review. "
                       "The options are: (A) positive, (B) negative. Just respond with the letter of the option (A/B).",
    # answer with the label word
    "base": "You are a bot that classifies the sentiment of a sentence from a movie review. "
            "The options are: negative, positive. Just respond with the option.",
    "minimal": "Sentiment: negative or positive?",
    "detailed": "You will read a sentence or phrase taken from a movie review (Stanford Sentiment Treebank). "
                "Decide whether it expresses a negative or a positive opinion about the movie. Pay attention to "
                "negation ('not good' is negative) and contrast ('but', 'although'): the overall opinion counts. "
                "Respond with exactly one word: negative or positive.",
    # two close paraphrases of `base` (same content, same verbalisers), for the instruction-paraphrase test (robust.py)
    "base_para1": "Classify the sentiment of this sentence taken from a movie review as negative or positive. "
                  "Answer with one word.",
    "base_para2": "Is the opinion expressed in this sentence from a movie review negative or positive? "
                  "Reply with just the label.",
    # does the model use the instruction at all? (robust.py, held-out only)
    "assistant": "You are a helpful assistant.",
    "inverted": "You are a bot that classifies the sentiment of a sentence from a movie review. The options are: "
                "negative, positive. Respond with the WRONG option: say positive if the sentence is negative, and "
                "negative if it is positive.",
    # domain-neutral instruction, used only on the OOD sets (robust.py)
    "neutral": "You are a bot that classifies the sentiment of a review. "
               "The options are: negative, positive. Just respond with the option.",
    "persona": "You are an experienced film critic. Read the review excerpt and tell me whether the reviewer's "
               "opinion is negative or positive. Respond with one word: negative or positive.",
}
VERB = {"letters": ("A", "B"), "letters_swapped": ("B", "A"), "words": ("negative", "positive"),
        "goodbad": ("bad", "good")}


def P(sys_key, verb="words", demos=()):
    return L.Prompt(system=SYS[sys_key], verbalisers=VERB[verb], demos=list(demos))


# --------------------------------------------------------------------------------------------------- evaluation
def ids_for(seed, fold, level, folds, is_sentence):
    ids = folds[seed][fold]
    return [i for i in ids if is_sentence[i]] if level == "sentences" else ids


def evaluate(name, model, prompt_fn, seeds=(0,), level="sentences", per_fold=False, adapter_fn=None,
             method="score", gen_kw=None, config=None):
    """prompt_fn(seed, fold, train_ids) -> Prompt.  per_fold: the prompt depends on the fold (few-shot demos), so
    it is evaluated per fold; otherwise every needed phrase is scored once and reused for all seeds/folds.
    adapter_fn(seed, fold) -> path of a LoRA adapter (one per fold) or None."""
    out_res, out_score = RESULTS / f"{name}.json", SCORES / f"{name}.json"
    signature = {"model": model, "level": level, "seeds": list(seeds), "method": method, "per_fold": per_fold,
                 "gen_kw": gen_kw or {}, **(config or {})}
    if not per_fold:   # the exact prompt (instruction, verbalisers, template), so that editing SYS invalidates the cache
        signature["prompt"] = repr(prompt_fn(None, None, None))
    if out_res.exists():
        old = json.load(open(out_res))
        assert old.get("signature") == json.loads(json.dumps(signature)), \
            f"{name}: cached result has another configuration; delete it to rerun\n{old.get('signature')}\n{signature}"
        print(f"[skip] {name}")
        return old
    train, _, _, folds, is_sentence = D.data()
    texts = [t for t, _ in train]
    gold = np.array([y for _, y in train])
    t0 = time.time()

    def run(prompt, ids, adapter=None):
        tok, m = get_model(model, adapter)
        sub = [texts[i] for i in ids]
        if method == "score":
            lp, mass = L.score(tok, m, prompt, sub)
            return {"logp": lp, "mass": mass, "pred": lp.argmax(-1)}
        labels, raw = L.generate(tok, m, prompt, sub, **(gen_kw or {}))
        return {"pred": labels, "raw": raw}

    cache = {}
    if not per_fold and adapter_fn is None:
        need = sorted({i for s in seeds for f in range(D.K) for i in ids_for(s, f, level, folds, is_sentence)})
        r = run(prompt_fn(None, None, None), need)
        pos = {i: j for j, i in enumerate(need)}
        cache = {"pos": pos, **r}

    runs, scores = [], []
    for s in seeds:
        acc, sacc = {}, {}
        for f in range(D.K):
            ids = ids_for(s, f, level, folds, is_sentence)
            if cache:
                j = [cache["pos"][i] for i in ids]
                r = {k: (v[j] if isinstance(v, np.ndarray) else [v[x] for x in j]) for k, v in cache.items() if k != "pos"}
            else:
                r = run(prompt_fn(s, f, D.training_ids(folds, s, f)), ids, adapter_fn(s, f) if adapter_fn else None)
            pred = np.asarray(r["pred"])
            correct = pred == gold[ids]
            sent = is_sentence[ids]
            if level == "all":
                acc[str(f)] = float(correct.mean())
            sacc[str(f)] = float(correct[sent].mean())
            rec = {"seed": s, "fold": f, "ids": list(map(int, ids)), "pred": pred.tolist()}
            if "logp" in r:
                rec["logp"] = r["logp"].astype(float).tolist()   # unrounded: rounding creates ties in confidence
                rec["mass"] = r["mass"].astype(float).tolist()
            if "raw" in r:
                rec["raw"] = r["raw"]
                rec["invalid"] = float((pred == -1).mean())
            runs.append(rec)
        scores.append(({"accuracies": acc} if level == "all" else {}) | {"sentence_accuracies": sacc})
    elapsed = time.time() - t0
    res = {"name": name, "model": model, "level": level, "seeds": list(seeds), "method": method,
           "config": config or {}, "signature": signature, "time_s": elapsed, "runs": runs}
    json.dump(scores, open(out_score, "w"))
    json.dump(res, open(out_res, "w"))   # written last: its existence marks a finished run
    sa = np.mean([v for sc in scores for v in sc["sentence_accuracies"].values()])
    extra = f", invalid {np.mean([r['invalid'] for r in runs]):.3f}" if method == "generate" else ""
    pa = (f"phrases {np.mean([v for sc in scores for v in sc['accuracies'].values()]):.4f}, "
          if level == "all" else "")
    print(f"{name}: {pa}sentences {sa:.4f}{extra}  ({elapsed:.0f}s)", flush=True)
    return res


def fewshot(sys_key, k, order="shuffled", demo_seed=0, verb="words"):
    """k demonstrations per class, full sentences from the training fold, drawn per fold."""
    _, _, _, _, is_sentence = D.data()
    train = D.data()[0]

    def fn(seed, fold, train_ids):
        pairs = [train[i] for i in train_ids]
        demos = L.sample_demos(pairs, k, seed=demo_seed * 1000 + seed * 10 + fold, order=order,
                               is_sentence=[is_sentence[i] for i in train_ids])
        return P(sys_key, verb, demos)
    return fn


def const(prompt):
    return lambda seed, fold, train_ids: prompt


# --------------------------------------------------------------------------------------------------- experiments
def A1():
    """Framing: letters (multiple choice) vs label words; free generation (tutorial) vs scoring the label tokens."""
    for key, verb in [("letters", "letters"), ("letters_swapped", "letters_swapped"), ("base", "words")]:
        evaluate(f"A1_{key}", "qwen-0.5b", const(P(key, verb)), config={"system": key, "verb": verb})
    evaluate("A1_base_generate", "qwen-0.5b", const(P("base")), method="generate",
             gen_kw={"max_new_tokens": 5}, config={"system": "base", "decoding": "greedy, free"})
    evaluate("A1_letters_generate", "qwen-0.5b", const(P("letters", "letters")), method="generate",
             gen_kw={"max_new_tokens": 5}, config={"system": "letters", "decoding": "greedy, free"})


def A2():
    """Instruction wording (0-shot, label words)."""
    for key in ["minimal", "detailed", "persona"]:
        evaluate(f"A2_{key}", "qwen-0.5b", const(P(key)), config={"system": key})
    SYS["base_goodbad"] = SYS["base"].replace("negative, positive", "bad, good")
    evaluate("A2_base_goodbad", "qwen-0.5b", const(P("base_goodbad", "goodbad")), config={"verb": "bad/good"})


def A3(sys_key="base"):
    """Few-shot: number of demonstrations, their order, and which ones (3 draws per k)."""
    for k in [1, 2, 4, 8]:
        evaluate(f"A3_k{k}", "qwen-0.5b", fewshot(sys_key, k), per_fold=True, config={"k_per_class": k})
        if k != 4:
            for ds in [1, 2]:
                evaluate(f"A3_k{k}_draw{ds}", "qwen-0.5b", fewshot(sys_key, k, demo_seed=ds), per_fold=True,
                         config={"k_per_class": k, "demo_seed": ds})
    for order in ["neg-first", "pos-first"]:
        evaluate(f"A3_k4_{order}", "qwen-0.5b", fewshot(sys_key, 4, order), per_fold=True,
                 config={"k_per_class": 4, "order": order})
    for ds in [1, 2]:
        evaluate(f"A3_k4_draw{ds}", "qwen-0.5b", fewshot(sys_key, 4, demo_seed=ds), per_fold=True,
                 config={"k_per_class": 4, "demo_seed": ds})


def A4():
    """Sampling parameters (free generation + parsing, 0-shot base prompt)."""
    for T, top_p in [(0.3, 1.0), (0.7, 1.0), (1.0, 1.0), (1.5, 1.0), (1.0, 0.9), (1.5, 0.9)]:
        for rep in [0, 1, 2]:
            evaluate(f"A4_T{T}_p{top_p}_r{rep}", "qwen-0.5b", const(P("base")), method="generate",
                     gen_kw={"max_new_tokens": 5, "do_sample": True, "temperature": T, "top_p": top_p, "seed": rep},
                     config={"temperature": T, "top_p": top_p, "rep": rep})


def A5(sys_key="base", k=4):
    """Other models: a different family of similar size (SmolLM2-360M) and a larger Qwen (1.5B)."""
    for model in ["smollm2-360m", "qwen-1.5b"]:
        evaluate(f"A5_{model}_0shot", model, const(P(sys_key)), config={"system": sys_key})
        evaluate(f"A5_{model}_k{k}", model, fewshot(sys_key, k), per_fold=True, config={"k_per_class": k})
    # what does SmolLM answer when it does not put its probability on the two label words?
    evaluate("A5_smollm2-360m_0shot_generate", "smollm2-360m", const(P(sys_key)), method="generate",
             gen_kw={"max_new_tokens": 5}, config={"system": sys_key, "decoding": "greedy, free"})


# ----------------------------------------------------------------------------------------------------------- LoRA
LORA_DIR = RESULTS / "lora"
LORA_BASE = dict(r=8, alpha=16, dropout=0.05, target_modules=("q_proj", "k_proj", "v_proj", "o_proj"), lr=2e-4,
                 batch_size=32)
ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
ALL_LINEAR = ATTN + ("gate_proj", "up_proj", "down_proj")


def dev_split(train_ids, seed, fold, groups, frac=1.0):
    """10% of the training fold's sentence groups as dev split (as P2's run()). frac < 1: only the first frac of the
    remaining (shuffled) groups is used for training, exactly as P2's run(frac=...) (so `@0.1` uses the same sentences)."""
    import random
    gs = sorted({groups[i] for i in train_ids})
    random.Random(seed * 100 + fold).shuffle(gs)
    dev_groups = set(gs[:len(gs) // 10])
    train_groups = set(gs[len(gs) // 10:][:int(round(frac * (len(gs) - len(gs) // 10)))])
    return [i for i in train_ids if groups[i] in train_groups], [i for i in train_ids if groups[i] in dev_groups]


def lora_run(name, seed, fold, cfg, sentences_only=False, max_steps=None, eval_every=300, save=True, train_seed=None,
             frac=1.0):
    """Train one LoRA adapter on (seed, fold)'s training fold minus its dev split. Returns info (also saved).
    seed selects the CV split (and the dev split); train_seed (default: seed) the initialisation and data order, so a
    repeated run on the same data can use another train_seed. cfg may set dtype='fp32' for the frozen base."""
    train_seed = seed if train_seed is None else train_seed
    out = LORA_DIR / name / f"seed-{seed}" / f"fold-{fold}"
    cfg_saved = {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}
    if (out / "info.json").exists():
        old = json.load(open(out / "info.json"))
        assert (old["config"] == cfg_saved and old["sentences_only"] == sentences_only and old["max_steps"] == max_steps
                and old.get("train_seed") == train_seed and old.get("frac") == frac), \
            f"{out}: cached adapter has another configuration; delete it to rerun"
        return old
    out.mkdir(parents=True, exist_ok=True)
    train, _, groups, folds, is_sentence = D.data()
    tr, dev = dev_split(D.training_ids(folds, seed, fold), seed, fold, groups, frac=frac)
    if sentences_only:
        tr = [i for i in tr if is_sentence[i]]
    print(f"[lora] {name} seed {seed} fold {fold}: {len(tr)} train, {len(dev)} dev, {cfg}", flush=True)
    for k in list(_models):
        del _models[k]
    kw = dict(cfg)
    if kw.get("dtype") == "fp32":
        kw["dtype"] = torch.float32
    tok, model, info = L.lora_train("qwen-0.5b", P("base"), [train[i] for i in tr], [train[i] for i in dev],
                                    max_steps=max_steps, eval_every=eval_every, seed=train_seed,
                                    save_to=str(out / "adapter") if save else None, **kw)
    info |= {"config": cfg_saved, "sentences_only": sentences_only, "n_train": len(tr), "n_dev": len(dev),
             "dev_ids": dev, "max_steps": max_steps, "train_seed": train_seed, "frac": frac}
    json.dump(info, open(out / "info.json", "w"), indent=1)
    del model
    if L.device() == "mps":
        torch.mps.empty_cache()
    print(f"[lora] {name}: best dev {info['best_dev_acc']:.4f} at step {info['best_step']}, "
          f"{info['trainable_params']:,} trainable, {info['train_time_s']:.0f}s, {info['peak_mem_gb']:.1f} GB", flush=True)
    return info


def B1():
    """LoRA hyperparameters on seed 0 / fold 0 (dev split only, 600 steps of 32 = ~19k phrases)."""
    grid = {
        "r1": dict(r=1, alpha=2), "r4": dict(r=4, alpha=8), "r8": {}, "r32": dict(r=32, alpha=64),
        "r8_all": dict(target_modules=ALL_LINEAR), "r32_all": dict(r=32, alpha=64, target_modules=ALL_LINEAR),
        "lr5e-5": dict(lr=5e-5), "lr1e-3": dict(lr=1e-3),
        "bs8": dict(batch_size=8), "bs64": dict(batch_size=64),
    }
    for key, over in grid.items():
        steps = 600 * 32 // (over.get("batch_size", 32))   # same number of examples
        lora_run(f"B1_{key}", 0, 0, LORA_BASE | over, max_steps=steps, eval_every=steps // 4, save=False)
    # noise yardstick: the default configuration with two more initialisations / data orders on the same split
    for ts in (1, 2):
        lora_run(f"B1_r8_ts{ts}", 0, 0, LORA_BASE, max_steps=600, eval_every=150, save=False, train_seed=ts)
    # precision: LoRA on an fp32 base (full fine-tuning below is fp32 too)
    lora_run("B1_r8_fp32", 0, 0, LORA_BASE | dict(dtype="fp32"), max_steps=600, eval_every=150, save=False)
    # phrases vs full sentences only: 4 epochs of the 4.9k sentences = ~600 steps (B1_r8 has a check at step 150 =
    # about as many examples as one epoch of sentences)
    lora_run("B1_r8_sentences", 0, 0, LORA_BASE | dict(epochs=4), sentences_only=True, max_steps=600, eval_every=150,
             save=False)
    # is one epoch enough? a 2-epoch schedule on the same fold (the 1-epoch run is B2 seed 0 / fold 0)
    lora_run("B1_r8_2ep", 0, 0, LORA_BASE | dict(epochs=2), eval_every=400, save=False)
    # full fine-tuning with the same budget: the resource (and accuracy) reference for LoRA (lr typical for full FT);
    # last, as it needs the most memory
    lora_run("B1_full", 0, 0, dict(full=True, lr=2e-5, batch_size=32), max_steps=600, eval_every=150, save=False)


B2_CFG = LORA_BASE   # default configuration; kept unless B1 shows a gain > 1 point (freeze rule below)


def B2():
    """Final LoRA: one adapter per seed and fold (1 epoch), scored on all phrases of the validation fold."""
    for s in D.SEEDS:
        for f in range(D.K):
            lora_run("B2", s, f, B2_CFG, eval_every=400)
    evaluate("B2_lora", "qwen-0.5b", const(P("base")), seeds=D.SEEDS, level="all",
             adapter_fn=lambda s, f: str(LORA_DIR / "B2" / f"seed-{s}" / f"fold-{f}" / "adapter"),
             config={"lora": {k: (list(v) if isinstance(v, tuple) else v) for k, v in B2_CFG.items()}})


def B3():
    """Label efficiency: LoRA on 10% of each training fold's sentences (exactly P2's `@0.1` subsets), seed 0, up to 5
    epochs with the best dev checkpoint (P2 trained its 10% models for up to 12 epochs with dev early stopping)."""
    for f in range(D.K):
        lora_run("B3_frac0.1", 0, f, B2_CFG | dict(epochs=5), eval_every=50, frac=0.1)
    evaluate("B3_lora@0.1", "qwen-0.5b", const(P("base")), seeds=[0], level="all",
             adapter_fn=lambda s, f: str(LORA_DIR / "B3_frac0.1" / f"seed-{s}" / f"fold-{f}" / "adapter"),
             config={"lora": {k: (list(v) if isinstance(v, tuple) else v) for k, v in (B2_CFG | dict(epochs=5)).items()},
                     "frac": 0.1})


# Freeze rule (written before the runs): keep the defaults below unless the exploration shows a gain larger than the
# 1-point ROPE (decided at P >= 0.95). The held-out set is the confirmatory test; CV numbers are post-selection.
BEST_SYS, BEST_K = "base", 4


def C():
    """Final prompting systems on all 3 seeds. 0-shot on all phrases (comparable with P1/P2 fold by fold); few-shot on
    full sentences only (comparable with P2 and the other P3 systems at sentence level): a few-shot prompt is ~20x
    longer than an SST phrase, so all 202k phrase-level scorings would cost hours in fp32."""
    evaluate("C_qwen0.5b_0shot", "qwen-0.5b", const(P(BEST_SYS)), seeds=D.SEEDS, level="all",
             config={"system": BEST_SYS})
    # demo_seed=100: new demonstration draws, not the ones whose seed-0 draw was looked at in A3
    evaluate(f"C_qwen0.5b_k{BEST_K}", "qwen-0.5b", fewshot(BEST_SYS, BEST_K, demo_seed=100), seeds=D.SEEDS,
             level="sentences", per_fold=True, config={"system": BEST_SYS, "k_per_class": BEST_K, "demo_seed": 100})
    evaluate("C_qwen1.5b_0shot", "qwen-1.5b", const(P(BEST_SYS)), seeds=D.SEEDS, level="sentences",
             config={"system": BEST_SYS})
    evaluate(f"C_qwen1.5b_k{BEST_K}", "qwen-1.5b", fewshot(BEST_SYS, BEST_K, demo_seed=100), seeds=D.SEEDS,
             level="sentences", per_fold=True, config={"system": BEST_SYS, "k_per_class": BEST_K, "demo_seed": 100})


def H():
    """Final LoRA adapters for the held-out and robustness sets (robust.py scores all systems there): one per seed,
    trained on all of train minus a dev split of 10% of the sentence groups."""
    train, _, groups, _, _ = D.data()
    all_ids = list(range(len(train)))
    cfg_saved = {k: (list(v) if isinstance(v, tuple) else v) for k, v in B2_CFG.items()}
    for s in D.SEEDS:
        out = LORA_DIR / "final" / f"seed-{s}"
        if (out / "info.json").exists():
            assert json.load(open(out / "info.json"))["config"] == cfg_saved, f"{out}: other configuration"
            continue
        out.mkdir(parents=True, exist_ok=True)
        tr, dev = dev_split(all_ids, s, 99, groups)
        for k in list(_models):
            del _models[k]
        print(f"[lora] final seed {s}: {len(tr)} train, {len(dev)} dev", flush=True)
        _, model, info = L.lora_train("qwen-0.5b", P("base"), [train[i] for i in tr], [train[i] for i in dev],
                                      eval_every=400, seed=s, save_to=str(out / "adapter"), **B2_CFG)
        info |= {"config": cfg_saved, "n_train": len(tr), "n_dev": len(dev)}
        json.dump(info, open(out / "info.json", "w"), indent=1)
        print(f"[lora] final seed {s}: best dev {info['best_dev_acc']:.4f} at step {info['best_step']}", flush=True)
        del model


GROUPS = {"A1": A1, "A2": A2, "A3": A3, "A4": A4, "A5": A5, "B1": B1, "B2": B2, "B3": B3, "C": C, "H": H}

if __name__ == "__main__":
    for g in sys.argv[1:]:
        print(f"=== {g}: {GROUPS[g].__doc__.strip()}", flush=True)
        GROUPS[g]()
