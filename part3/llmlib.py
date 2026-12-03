"""LLM helpers for Project 3 (group 42): prompting an instruct LLM as a sentiment classifier on SST-2, and LoRA.

Classification is read from the next-token distribution after the prompt (one forward pass, no sampling):
    score(y) = log p(verbaliser(y) | prompt)
The prediction is the label whose verbaliser token is most probable. This is greedy decoding *restricted* to the valid
answers, so every prediction is valid. `generate` does free generation + parsing (as in the tutorial's generate.py)
for the sampling experiments and to count invalid answers.
"""
import time
import random
from dataclasses import dataclass, field

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODELS = {
    "qwen-0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "smollm2-360m": "HuggingFaceTB/SmolLM2-360M-Instruct",
}


def device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load(name, adapter=None, dtype=torch.float32):
    """Scoring/generation in fp32: in bf16 on MPS the result depends on the batch composition (~0.5% of predictions
    flip between batch sizes); in fp32 the difference is < 1e-4 in log-probability. Training uses bf16 (lora_train)."""
    mid = MODELS.get(name, name)
    tok = AutoTokenizer.from_pretrained(mid)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"   # batched decoding with a decoder-only LM: the last position must be the real last token
    model = AutoModelForCausalLM.from_pretrained(mid, dtype=dtype).to(device())
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tok, model


@dataclass
class Prompt:
    """system: the instruction; verbalisers: the answer word for label 0 and label 1;
    demos: few-shot (text, label) pairs, shown as earlier user/assistant turns; template: the user turn."""
    system: str
    verbalisers: tuple = ("negative", "positive")
    demos: list = field(default_factory=list)
    template: str = "Input: {text}\nAnswer:"

    def messages(self, text):
        msgs = [{"role": "system", "content": self.system}]
        for t, y in self.demos:
            msgs += [{"role": "user", "content": self.template.format(text=t)},
                     {"role": "assistant", "content": self.verbalisers[y]}]
        msgs.append({"role": "user", "content": self.template.format(text=text)})
        return msgs


def render(tok, prompt, text, answer=None):
    msgs = prompt.messages(text)
    if answer is not None:
        msgs = msgs + [{"role": "assistant", "content": answer}]
        return tok.apply_chat_template(msgs, tokenize=False)
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def verbaliser_ids(tok, prompt):
    """First token of each verbaliser as the assistant would start it. Must be distinct. (The training target.)"""
    ids = [tok.encode(v, add_special_tokens=False)[0] for v in prompt.verbalisers]
    assert len(set(ids)) == len(ids), f"verbalisers share a first token: {prompt.verbalisers}"
    return ids


def verbaliser_variants(tok, prompt):
    """Per label, the first tokens of its surface forms: 'negative', 'Negative', ' negative', ' Negative' (deduplicated;
    a token that also starts another label's form is dropped). p(label) = sum over its forms, so a model that answers
    'Negative' is not counted as off-label. The canonical form (verbaliser_ids) is always included."""
    forms = lambda v: [v, v[:1].upper() + v[1:], " " + v, " " + v[:1].upper() + v[1:]]
    sets = [list(dict.fromkeys(tok.encode(f, add_special_tokens=False)[0] for f in forms(v))) for v in prompt.verbalisers]
    canon = verbaliser_ids(tok, prompt)
    out = []
    for y, ids in enumerate(sets):
        others = {i for z, o in enumerate(sets) if z != y for i in o}
        out.append([i for i in ids if i not in others or i == canon[y]])
    return out


def last_logits(model, enc):
    """Next-token logits at the last position. Position ids follow the attention mask, so a left-padded item gets the
    same positions as when it is alone in a batch (as model.generate does); without them the positions are shifted by
    the padding, which is equivalent in exact arithmetic (RoPE is relative) but not in bf16."""
    pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
    return model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], position_ids=pos,
                 use_cache=False, logits_to_keep=1).logits[:, -1, :].float()


@torch.inference_mode()
def score(tok, model, prompt, texts, batch_size=64, sort_by_length=True, max_tokens=16384):
    """Returns (logp, mass): logp[i, y] = log p(label y | prompt) renormalised over the labels (a proper 2-class
    distribution), where p(label) sums the first tokens of the label's surface forms (verbaliser_variants); mass[i] = the
    total probability of those tokens under the full vocabulary (how much the model answers with a label at all)."""
    var = verbaliser_variants(tok, prompt)
    logp = np.zeros((len(texts), len(var)), dtype=np.float32)
    mass = np.zeros(len(texts), dtype=np.float32)
    rendered = [render(tok, prompt, t) for t in texts]
    lens = [len(tok(r, add_special_tokens=False)["input_ids"]) for r in rendered]
    order = np.argsort([-n for n in lens], kind="stable") if sort_by_length else np.arange(len(texts))   # less padding
    s = 0
    while s < len(texts):   # batches capped at max_tokens padded tokens (the longest item comes first)
        bs = max(1, min(batch_size, max_tokens // lens[order[s]]))
        idx = order[s:s + bs]
        s += bs
        enc = tok([rendered[i] for i in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        full = torch.log_softmax(last_logits(model, enc), dim=-1)
        lp = torch.stack([torch.logsumexp(full[:, v], dim=-1) for v in var], dim=-1)
        mass[idx] = lp.exp().sum(-1).cpu().numpy()
        logp[idx] = torch.log_softmax(lp, dim=-1).cpu().numpy()
    return logp, mass


def parse(answer, prompt):
    """Free-form answer -> label, -1 if none / both verbalisers occur. Single-letter verbalisers (A/B) must be the
    first word of the answer (ignoring brackets and punctuation): 'B', '(B)', 'B.'; a substring test would match the
    'a' in any word."""
    a = answer.strip().lower()
    if all(len(v) == 1 for v in prompt.verbalisers):
        first = a.split()[0].strip("()[].,:;") if a.split() else ""
        hits = [y for y, v in enumerate(prompt.verbalisers) if first == v.lower()]
    else:
        hits = [y for y, v in enumerate(prompt.verbalisers) if v.lower() in a]
    return hits[0] if len(hits) == 1 else -1


@torch.inference_mode()
def generate(tok, model, prompt, texts, batch_size=64, max_new_tokens=5, do_sample=False, temperature=1.0,
             top_p=1.0, seed=0):
    """Free generation + parsing (the tutorial's approach). Returns (labels with -1 = invalid, raw answers)."""
    from transformers import GenerationConfig
    torch.manual_seed(seed)
    out_labels, out_text = [None] * len(texts), [None] * len(texts)
    order = np.argsort([-len(t) for t in texts])
    # An explicit config: the models' own generation_config.json would otherwise add e.g. Qwen's repetition_penalty
    # 1.1 (which penalises the label words, since they occur in the instruction) and top_k 20.
    cfg = GenerationConfig(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                           do_sample=do_sample, repetition_penalty=1.0, num_beams=1,
                           temperature=temperature if do_sample else None, top_p=top_p if do_sample else None,
                           top_k=0 if do_sample else None)
    kw = {"generation_config": cfg}
    for s in range(0, len(texts), batch_size):
        idx = order[s:s + batch_size]
        enc = tok([render(tok, prompt, texts[i]) for i in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, **kw)[:, enc["input_ids"].shape[1]:]
        for i, a in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            out_text[i], out_labels[i] = a, parse(a, prompt)
    return np.array(out_labels), out_text


def sample_demos(pairs, k_per_class, seed, order="shuffled", is_sentence=None):
    """k demonstrations per class from `pairs` (the training fold), full sentences only when is_sentence is given.
    order: 'shuffled', 'neg-first', 'pos-first' (all of one class, then the other)."""
    rng = random.Random(seed)
    pool = [p for i, p in enumerate(pairs) if is_sentence is None or is_sentence[i]]
    by_class = {y: [p for p in pool if p[1] == y] for y in (0, 1)}
    demos = {y: rng.sample(by_class[y], k_per_class) for y in (0, 1)}
    if order == "neg-first":
        return demos[0] + demos[1]
    if order == "pos-first":
        return demos[1] + demos[0]
    out = demos[0] + demos[1]
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------------------------------------------------- LoRA
def lora_train(name, prompt, train_pairs, dev_pairs, r=8, alpha=16, dropout=0.05,
               target_modules=("q_proj", "k_proj", "v_proj", "o_proj"), lr=2e-4, batch_size=32, epochs=1,
               eval_every=400, max_steps=None, seed=0, save_to=None, log=print, full=False, dtype=torch.bfloat16):
    """LoRA on the answer token only: the loss is -log p(verbaliser(y) | prompt) over the full vocabulary (= SFT with
    the loss restricted to the assistant's answer). The base weights stay frozen. Every `eval_every` steps the model is
    scored on dev_pairs; the adapter with the best dev accuracy is kept (early stopping on a dev split, as in P2).
    Returns a dict with the training curve, time, peak memory and trainable-parameter counts.
    full=True: full fine-tuning instead (all weights trainable, fp32 weights and AdamW states; LoRA arguments ignored),
    used as a resource/accuracy reference for LoRA. dtype: the frozen base's precision for LoRA (bf16 by default; fp32
    to compare with full fine-tuning at equal precision).
    The curve logs the dev accuracy, the dev NLL of the gold label over the two labels, and the dev cross-entropy over
    the full vocabulary; info['dev'] holds the dev log-probs and mass at the best checkpoint."""
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if full:
        tok, model = load(name, dtype=torch.float32)
    else:
        tok, model = load(name, dtype=dtype)   # LoRA weights are kept in fp32 by peft (autocast_adapter_dtype)
        model = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                                                 target_modules=list(target_modules), task_type="CAUSAL_LM"))
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    ids = verbaliser_ids(tok, prompt)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    data = list(train_pairs)
    steps_per_epoch = len(data) // batch_size
    total = steps_per_epoch * epochs if max_steps is None else min(max_steps, steps_per_epoch * epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * max(0.0, 1 - s / total))
    dev_texts, dev_gold = [t for t, _ in dev_pairs], np.array([y for _, y in dev_pairs])

    def dev_eval():
        model.eval()
        lp, mass = score(tok, model, prompt, dev_texts)
        model.train()
        lg = lp[np.arange(len(lp)), dev_gold]
        # -log p(gold label, any surface form) over the full vocabulary (a lower bound on the training loss, which
        # uses the canonical token only)
        return float((lp.argmax(-1) == dev_gold).mean()), float(-lg.mean()), float(-(lg + np.log(mass)).mean()), lp, mass

    curve, best, best_state, best_dev = [], -1.0, None, None
    if device() == "mps":
        torch.mps.empty_cache()
    if device() == "cuda":
        torch.cuda.reset_peak_memory_stats()
    mem = lambda: (torch.mps.driver_allocated_memory() if device() == "mps" else
                   torch.cuda.max_memory_allocated() if device() == "cuda" else 0) / 1e9
    peak_mem, eval_time = 0.0, 0.0   # MPS has no peak counter: the maximum of the driver allocation after each step
    t0, step, losses = time.time(), 0, []
    model.train()
    for ep in range(epochs):
        random.Random(seed * 1000 + ep).shuffle(data)
        for s in range(steps_per_epoch):
            if step >= total:
                break
            b = data[s * batch_size:(s + 1) * batch_size]
            enc = tok([render(tok, prompt, t) for t, _ in b], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(model.device)
            y = torch.tensor([ids[l] for _, l in b], device=model.device)
            loss = torch.nn.functional.cross_entropy(last_logits(model, enc), y)
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append(loss.item())
            step += 1
            peak_mem = max(peak_mem, mem())
            if step % eval_every == 0 or step == total:
                te = time.time()
                acc, nll2, ce, dev_lp, dev_mass = dev_eval()
                eval_time += time.time() - te
                curve.append({"step": step, "train_loss": float(np.mean(losses[-eval_every:])), "dev_acc": acc,
                              "dev_nll_2class": nll2, "dev_nll_label_full_vocab": ce, "time": time.time() - t0})
                log(f"  step {step}/{total} loss {curve[-1]['train_loss']:.3f} dev acc {acc:.4f} "
                    f"({time.time() - t0:.0f}s)")
                if acc > best:
                    best = acc
                    best_dev = {"logp": dev_lp.astype(float).tolist(), "mass": dev_mass.astype(float).tolist()}
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items() if full or "lora_" in k}
    train_time = time.time() - t0 - eval_time
    res = model.load_state_dict(best_state, strict=False)
    assert not res.unexpected_keys and best_state, "best LoRA state was not restored"
    model.eval()
    if save_to is not None:
        model.save_pretrained(save_to)
    info = {"trainable_params": n_train, "all_params": n_all, "train_time_s": train_time, "eval_time_s": eval_time,
            "peak_mem_gb": peak_mem, "device": device(),
            "steps": step, "best_dev_acc": best, "curve": curve, "dev": best_dev, "base_dtype": "torch.float32" if full else str(dtype),
            "best_step": max(curve, key=lambda c: c["dev_acc"])["step"]}
    return tok, model, info
