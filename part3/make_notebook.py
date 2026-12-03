"""Builds p3_group42.ipynb (markdown cells M, code cells C). Usage: python make_notebook.py p3_group42.ipynb
The written conclusions live in TEXT (filled in after the runs); a cell whose text is missing gets a placeholder."""
import sys
import nbformat as nbf

OUT = sys.argv[1]
cells = []
M = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
C = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))
try:
    from notebook_text import TEXT
except ImportError:
    TEXT = {}
T = lambda key: M(TEXT.get(key, f"*[conclusions {key}: to be written]*"))

# =====================================================================================================================
M(r"""
# Project 3: Group 42

LLMs as sentiment classifiers on **SST-2**: prompting (0-shot and few-shot) and LoRA fine-tuning, compared with Projects 1 and 2 on the same data, the same sentence-grouped folds and seeds; then robustness tests. Task: `project.ipynb`.

Plan:
1. Prompting (Q1): model, framing, instruction, demonstrations, sampling, other models
2. Fine-tuning (Q2): LoRA, its hyperparameters and resources, full fine-tuning as reference
3. Comparisons (Q3): LLM approaches, P1 and P2, label efficiency, resources, held-out
4. Robustness (Q4): out-of-domain data, paraphrases, typos, instruction wording
5. Avoiding misleading users (Q5): ideas; selective prediction tested empirically (*extra mile*)
6. Costs and broader impact

**Code.** `run_p3.py` (experiments), `robust.py` (robustness sets and runs), `llmlib.py` (prompting, scoring, LoRA), `p3data.py` (folds), `p2wrap.py` (P2 systems on new texts), `p3analysis.py` (statistics). `run_all.sh` runs everything in order on one Apple M5 Max (MPS). This notebook only loads the outputs: `p3_scores/` (fold accuracies, in git) and `results/p3_group42/` (predictions, adapters, logs; not in git).

**How the LLM classifies.** Chat template with a system instruction and the user turn `Input: <text>\nAnswer:`. One forward pass gives the next-token distribution; p(label) is the probability of the label word as the first answer token (summed over its surface forms `negative` / `Negative` / ` negative` / ` Negative`), renormalised over the two labels. The prediction is the more probable label. This is greedy decoding restricted to the valid answers: every prediction is valid, and we get a probability per label. For the sampling experiments we use free generation and parse the answer, like the tutorial's `generate.py` (but with an explicit generation configuration: the models' defaults would add e.g. a repetition penalty). Scoring runs in fp32: in bf16 on MPS the result depends slightly on how items are batched (~0.5% of predictions flipped between batch sizes), in fp32 it does not (< 1e-4 in log-probability). LoRA training uses a bf16 base with fp32 adapters.

**How we compare systems** (as in P1/P2). Each fold gets an accuracy over all phrases of its validation fold (*phrase-level*, as P1) and over its full sentences only (*sentence-level*, closer to the held-out set). Two systems are compared with the Bayesian correlated t-test with a ROPE of ±1 point; we call an outcome only when its probability is at least 0.95 (0.95–0.96: borderline), otherwise *undecided*. Exploration (sections 1–2) uses the seed-0 folds; the final systems (section 3) use 3 seeds. For deterministic 0-shot systems we add a bootstrap over sentences (same items, no training randomness). On the held-out and robustness sets: bootstrap intervals that resample runs (seeds, demonstration draws) and items.

**Primary comparisons**, fixed before the runs (everything else is exploratory): (1) LoRA vs the P2 LSTM, (2) Qwen-0.5B 0-shot vs the P2 LSTM, (3) LoRA vs Qwen-0.5B 0-shot. **Freeze rule**, also fixed before the runs: the default instruction (`base`), k = 4 and the LoRA configuration (r = 8 on q/k/v/o, lr 2e-4, batch 32, 1 epoch) are kept unless exploration shows a gain larger than the ROPE. The choices are made on the CV folds, so the CV numbers of the final systems are post-selection; the held-out set is the confirmatory test.

**Terms.** *Margin*: log p(positive) − log p(negative). *AUC*: how well the margin separates the two classes, independent of any threshold (0.5 = chance, 1 = perfect). *Error-detection AUROC* (section 5): how well a system's confidence separates its correct from its wrong answers. *ECE* (expected calibration error): mean gap between confidence and accuracy over confidence bins. *Brier score*: mean squared error of the probability of the gold label (binary form). *Difference in differences*: system B's accuracy drop from held-out to a shifted set minus system A's drop. *Fragment*: an SST phrase that is not a full sentence.

> **Use of AI tools:** Most of this notebook was produced with Claude (Anthropic): nearly all code, all experiment runs, the analyses, and the written text and conclusions.
""")

T('key')

C(r"""
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import p3data as D
import p3analysis as A

pd.set_option('display.max_colwidth', 110)
R = Path('results/p3_group42')
train, heldout, groups, folds, is_sentence = D.data()
gold = np.array([y for _, y in train])
held_gold = np.array([y for _, y in heldout])
print(len(train), 'train phrases,', is_sentence.sum(), 'full sentences,', len(heldout), 'held-out sentences')

def res(name):
    return json.load(open(R / f'{name}.json'))

def flat(name, key='pred'):
    'concatenate a key over the runs (seed-0 exploration: the 5 folds)'
    return np.concatenate([np.asarray(x[key]) for x in res(name)['runs']])

def ids_of(name):
    return np.concatenate([x['ids'] for x in res(name)['runs']])

def fold_of(name):
    return np.concatenate([[x['fold']] * len(x['ids']) for x in res(name)['runs']])

def sent_acc(name):
    return A.scores(name, 'sentence_accuracies')[0].mean()

def label_stats(name):
    r = res(name)
    pred, ids = flat(name), ids_of(name)
    out = {'accuracy': sent_acc(name), 'predicted positive': (pred == 1).mean()}
    if 'logp' in r['runs'][0]:
        lp = flat(name, 'logp'); margin = lp[:, 1] - lp[:, 0]; fo = fold_of(name)
        out['p(answer is a label)'] = flat(name, 'mass').mean()
        # AUC per fold, averaged: few-shot prompts differ per fold, so their margins must not be pooled
        out['AUC'] = np.mean([A.auc(margin[fo == f], gold[ids][fo == f]) for f in np.unique(fo)])
        # threshold fitted on the other folds: only meaningful when every fold uses the same prompt
        out['accuracy, CV threshold'] = (A.cv_threshold_accuracy(margin, gold[ids], fo)[0]
                                         if not r['signature'].get('per_fold') else np.nan)
    if 'invalid' in r['runs'][0]:
        out['invalid'] = np.mean([x['invalid'] for x in r['runs']])
    return out

def correct(name):
    return flat(name) == gold[ids_of(name)]

def item_compare(pairs):
    'bootstrap over sentences for deterministic systems on the same sentences'
    rows = []
    for a, b in pairs:
        assert (ids_of(a) == ids_of(b)).all()
        rows.append({'A': nm(a), 'B': nm(b), **A.item_bootstrap_compare(correct(a), correct(b))})
    return pd.DataFrame(rows).round(4)

NAMES = {'A1_base': '0.5B 0-shot (base)', 'A1_letters': 'letters', 'A1_base_generate': 'base, free generation', 'A2_minimal': 'minimal',
         'A2_detailed': 'detailed', 'A2_persona': 'persona', 'A2_base_goodbad': 'base, bad/good', 'A3_k4_neg-first': 'k=4 negatives first',
         'A3_k4_pos-first': 'k=4 positives first', 'A5_qwen-1.5b_0shot': '1.5B 0-shot', 'A5_qwen-1.5b_k4': '1.5B k=4',
         'A5_smollm2-360m_0shot': 'SmolLM2 0-shot', 'A5_smollm2-360m_k4': 'SmolLM2 k=4',
         'P1:mlp_tfidf': 'P1 MLP+TF-IDF', 'P2:lstm_ft': 'P2 LSTM', 'P2:pool_ft': 'P2 pool', 'P2:lstm_ft@0.1': 'P2 LSTM @10%',
         'P2:pool_ft@0.1': 'P2 pool @10%', 'C_qwen0.5b_0shot': 'Qwen0.5B 0-shot', 'C_qwen0.5b_k4': 'Qwen0.5B k=4',
         'C_qwen1.5b_0shot': 'Qwen1.5B 0-shot', 'C_qwen1.5b_k4': 'Qwen1.5B k=4', 'B2_lora': 'Qwen0.5B + LoRA', 'B3_lora@0.1': 'LoRA @10%',
         'qwen0.5b_0shot': 'Qwen0.5B 0-shot', 'lora': 'Qwen0.5B + LoRA', 'qwen0.5b_k4': 'Qwen0.5B k=4', 'qwen1.5b_0shot': 'Qwen1.5B 0-shot',
         'qwen1.5b_k4': 'Qwen1.5B k=4'}
for k in (1, 2, 4, 8):
    NAMES[f'A3_k{k}'] = f'k={k} draw 0'
    for d in (1, 2):
        NAMES[f'A3_k{k}_draw{d}'] = f'k={k} draw {d}'
nm = lambda x: NAMES.get(x, x)

def cv_compare(pairs, score='sentence_accuracies', seeds=None):
    rows = []
    for a, b in pairs:
        r = A.compare(a, b, score, seeds=seeds)
        r['verdict'] = {f'{a} better': 'A better', f'{b} better': 'B better'}.get(r['verdict'], r['verdict'])
        r['A'], r['B'] = nm(a), nm(b)
        rows.append(r)
    return pd.DataFrame(rows).round(4)

print('gold share positive, seed-0 sentences:', gold[ids_of('A1_base')].mean().round(3))
""")

# ------------------------------------------------------------------------------------------------------------------ 1
M(r"""
## 1. Prompting

### 1a. Which LLM

**Qwen2.5-0.5B-Instruct** (494M parameters) is our main model: it is instruction-tuned (so it can follow a 0-shot instruction), it is the course's default, and it is small enough to score all 67k SST-2 phrases per configuration and to train 15 + 3 LoRA adapters and a full fine-tuning reference on one laptop GPU. We compare it with a model of another family and similar size, **SmolLM2-360M-Instruct**, and with the next Qwen size, **Qwen2.5-1.5B-Instruct** (3× the parameters; Llama-3.2-3B of the tutorial is 6× larger and gated). Every method (0-shot, few-shot, LoRA) is compared on the same 0.5B model, so the differences between methods are not differences between models.

### 1b. Framing: letters, label words, scoring vs generation

The tutorial frames classification as a multiple-choice question ("(A) World, (B) Sports, … respond with the letter"). We compare letters (in both orders) with answering the label word itself, and scoring the label tokens with free generation + parsing. *AUC*: how well the label margin (log p(positive) − log p(negative)) separates the classes, independent of the threshold; *accuracy, CV threshold*: the decision threshold on that margin is fitted on the other folds (a calibration that never sees the fold it is applied to).
""")
C(r"""
rows = {'letters (A) negative (B) positive': 'A1_letters', 'letters swapped (A) positive (B) negative': 'A1_letters_swapped',
        'label words negative / positive': 'A1_base', 'letters, free generation': 'A1_letters_generate',
        'label words, free generation': 'A1_base_generate'}
display(pd.DataFrame({k: label_stats(v) for k, v in rows.items()}).T.round(3))
print('scoring vs free generation, same predictions on', (flat('A1_base') == flat('A1_base_generate')).mean().round(4), 'of the sentences')
print('free-generation answers (letters):', Counter(a.strip() for x in res('A1_letters_generate')['runs'] for a in x['raw']).most_common(4))
item_compare([('A1_letters', 'A1_base'), ('A1_base', 'A1_base_generate')])
""")
T('1b')

M(r"""
### 1c. Does the instruction matter?

All 0-shot with label words. `base`: "You are a bot that classifies the sentiment of a sentence from a movie review. The options are: negative, positive. Just respond with the option." `minimal`: "Sentiment: negative or positive?". `detailed`: says the data is SST and explains negation and contrast. `persona`: "You are an experienced film critic…". `good/bad`: `base` with the labels *bad* / *good*. These instructions are deterministic, so we compare them with a bootstrap over the 6,885 sentences (and, as in P1/P2, the fold-level correlated t-test, which is conservative here).
""")
C(r"""
rows = {'base': 'A1_base', 'minimal': 'A2_minimal', 'detailed': 'A2_detailed', 'persona': 'A2_persona', 'base, good/bad': 'A2_base_goodbad'}
display(pd.DataFrame({k: label_stats(v) for k, v in rows.items()}).T.round(3))
pairs = [('A1_base', v) for v in ['A2_minimal', 'A2_detailed', 'A2_persona', 'A2_base_goodbad']]
display(item_compare(pairs))
cv_compare(pairs)
""")
T('1c')

M(r"""
### 1d. Demonstrations: number, choice, order

Demonstrations are full sentences sampled from the training fold (never from the validation fold), k per class, shown as earlier user/assistant turns. For every k there are 3 random draws (`draw 0/1/2`); for k = 4 also two fixed orders of draw 0 (all negative demonstrations first, or all positive). The draws differ per fold, so the fold scores include the variance due to *which* demonstrations were drawn; here the fold-level test is the right one (a bootstrap over sentences would ignore that variance).
""")
C(r"""
draws = {k: [f'A3_k{k}'] + [f'A3_k{k}_draw{d}' for d in (1, 2)] for k in (1, 2, 4, 8)}
rows = []
for k, names in draws.items():
    accs = [sent_acc(n) for n in names]
    per_fold = np.array([A.scores(n, 'sentence_accuracies')[0] for n in names])
    rows.append({'k per class': k, 'draw 0': accs[0], 'draw 1': accs[1], 'draw 2': accs[2], 'mean of draws': np.mean(accs),
                 'range of draws': max(accs) - min(accs), 'mean per-fold range over draws': (per_fold.max(0) - per_fold.min(0)).mean(),
                 'predicted positive': np.mean([(flat(n) == 1).mean() for n in names])})
rows.insert(0, {'k per class': 0, 'draw 0': sent_acc('A1_base'), 'mean of draws': sent_acc('A1_base'), 'range of draws': 0.0,
                'predicted positive': (flat('A1_base') == 1).mean()})
display(pd.DataFrame(rows).set_index('k per class').round(4))
fig, ax = plt.subplots(figsize=(5, 3))
for k, names in draws.items():
    ax.scatter([k] * 3, [sent_acc(n) for n in names], color='C0', alpha=.7)
ax.plot(list(draws), [np.mean([sent_acc(n) for n in v]) for v in draws.values()], 'C0-', label='mean of 3 draws')
ax.axhline(sent_acc('A1_base'), color='k', ls='--', lw=1, label='0-shot')
ax.set_xscale('log', base=2); ax.set_xticks(list(draws)); ax.set_xticklabels(list(draws))
ax.set_xlabel('demonstrations per class'); ax.set_ylabel('sentence accuracy (seed-0 folds)'); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
order = {'k=4 draw 0, shuffled': 'A3_k4', 'k=4 draw 0, negatives first': 'A3_k4_neg-first', 'k=4 draw 0, positives first': 'A3_k4_pos-first'}
display(pd.DataFrame({k: label_stats(v) for k, v in order.items()}).T.round(3))
cv_compare([('A1_base', draws[k][i]) for k in (1, 2, 4, 8) for i in range(3)] + [('A3_k4', 'A3_k4_neg-first'), ('A3_k4', 'A3_k4_pos-first')])
""")
T('1d')

M(r"""
### 1e. Sampling parameters

Free generation with the `base` prompt, sampling at temperature T and nucleus top-p (top-k off, no repetition penalty), 3 sampling seeds each; T = 0 is greedy decoding. *Predicted*: the expected accuracy of sampling from the model's own label distribution, computed from the scoring run's log-probabilities (p^(1/T), renormalised over the labels; without top-p and assuming the answer is a label word): if it matches the measured accuracy, the loss is explained by the model's uncertainty alone.
""")
C(r"""
lp0 = flat('A1_base', 'logp'); g0 = gold[ids_of('A1_base')]
def expected_acc(T, lp=lp0, g=g0):
    z = lp / T
    p = np.exp(z - np.logaddexp(z[:, 0], z[:, 1])[:, None])
    return p[np.arange(len(g)), g].mean()
rows = [{'T': 0.0, 'top_p': 1.0, 'accuracy (mean of 3)': sent_acc('A1_base_generate'), 'sd over sampling seeds': 0.0,
         'invalid': label_stats('A1_base_generate')['invalid'], 'predicted': correct('A1_base').mean()}]
for T in [0.3, 0.7, 1.0, 1.5]:
    for p in [1.0, 0.9]:
        names = [f'A4_T{T}_p{p}_r{r}' for r in range(3)]
        if not (R / f'{names[0]}.json').exists():
            continue
        accs = [sent_acc(n) for n in names]
        rows.append({'T': T, 'top_p': p, 'accuracy (mean of 3)': np.mean(accs), 'sd over sampling seeds': np.std(accs, ddof=1),
                     'invalid': np.mean([label_stats(n)['invalid'] for n in names]), 'predicted': expected_acc(T) if p == 1.0 else np.nan})
samp = pd.DataFrame(rows)
display(samp.round(4))
fig, ax = plt.subplots(figsize=(5, 3))
for p, g in samp.groupby('top_p'):
    ax.errorbar(g['T'], g['accuracy (mean of 3)'], yerr=g['sd over sampling seeds'], marker='o', label=f'top-p {p}')
g = samp[samp.top_p == 1.0]
ax.plot(g['T'], g['predicted'], 'k--', lw=1, label='predicted from p(label)')
ax.set_xlabel('temperature'); ax.set_ylabel('sentence accuracy (seed-0 folds)'); ax.legend(); plt.tight_layout(); plt.show()
print('share of sentences where the greedy answer has p < 0.9:', (np.exp(lp0.max(1)) < 0.9).mean().round(3))
""")
T('1e')

M(r"""
### 1f. Other LLMs
""")
C(r"""
rows = {'Qwen2.5-0.5B 0-shot': 'A1_base', 'Qwen2.5-0.5B k=4 (draw 0)': 'A3_k4',
        'SmolLM2-360M 0-shot': 'A5_smollm2-360m_0shot', 'SmolLM2-360M k=4': 'A5_smollm2-360m_k4',
        'Qwen2.5-1.5B 0-shot': 'A5_qwen-1.5b_0shot', 'Qwen2.5-1.5B k=4': 'A5_qwen-1.5b_k4'}
display(pd.DataFrame({k: label_stats(v) | {'time (s)': res(v)['time_s']} for k, v in rows.items()}).T.round(3))
print('SmolLM2 0-shot, free generation:', Counter(a.strip()[:20] for x in res('A5_smollm2-360m_0shot_generate')['runs'] for a in x['raw']).most_common(5))
display(item_compare([('A1_base', 'A5_qwen-1.5b_0shot'), ('A1_base', 'A5_smollm2-360m_0shot')]))
cv_compare([('A5_qwen-1.5b_0shot', 'A5_qwen-1.5b_k4'), ('A3_k4', 'A5_qwen-1.5b_k4'), ('A5_smollm2-360m_0shot', 'A5_smollm2-360m_k4')])
""")
T('1f')

# ------------------------------------------------------------------------------------------------------------------ 2
M(r"""
## 2. Fine-tuning with LoRA

### 2a. Approach

**LoRA** (Hu et al., 2021). The pretrained weights W stay frozen; for selected weight matrices we learn a low-rank update, W' = W + (α/r)·B·A with B ∈ ℝ^{d×r}, A ∈ ℝ^{r×k}, r ≪ d, k. With r = 8 on the attention projections (q, k, v, o) of Qwen2.5-0.5B this is 1.08M trainable parameters, 0.22% of the model. Intuitively: the update needed to adapt a pretrained model to one task is assumed to have low rank, so we only learn its few directions. What this saves:
- **Optimiser memory.** Only the adapter needs a gradient and Adam's two moment estimates. Full fine-tuning needs them for all 494M parameters (plus fp32 weights): ~8 GB of training state, against ~17 MB for LoRA.
- **Storage.** One adapter is ~4 MB, so 18 adapters cost 75 MB instead of 18 model copies of ~1–2 GB.
- **No inference cost.** B·A can be merged into W after training.

What it does *not* save: the forward and backward pass still go through all frozen layers (the gradient for the adapters in the lower layers has to flow through them), and the activations of the batch are stored. Section 2b measures this.

**Settings.** α = 2r, so the update scale α/r = 2 at every rank (the learning rate then means the same for every rank we compare); LoRA dropout 0.05; A initialised randomly and B at zero, so B·A = 0 and training starts exactly at the pretrained (0-shot) model. AdamW, 50 warm-up steps, then the learning rate decays linearly to 0 at the end of the run. Each label word is a single token for both Qwen sizes and SmolLM2 (checked).

**What we train.** The tutorial's `fine_tuning.py` uses the LM loss on the whole chat (system prompt and review included). We put the loss only on the answer token: −log p(label word | prompt) over the full vocabulary, i.e. exactly the decision we evaluate (a loss on the prompt and review text would also train the model to predict the reviews, which we never use). Same prompt as 0-shot (`base`). Each adapter trains for a fixed budget (1 epoch); we keep the checkpoint with the best accuracy on a dev split (10% of the training fold's sentence groups, as P2's `run()`), so the validation fold is only used for scoring. With a learning rate that decays to 0, the last checkpoint is often the best: that alone does not show the model is undertrained.

### 2b. Hyperparameters, resources, and full fine-tuning

Search on seed 0, fold 0: a fixed budget of ~19.2k training phrases (600 steps of batch 32; batch 8: 2,400 steps, batch 64: 300 steps; each run has its own complete warm-up + decay schedule), dev accuracy on the 5.6k dev phrases. (`B2` = the final 1-epoch run of this fold, 1,523 steps, and `r8_2ep` = 3,046 steps are shown in the table for reference but have other budgets.) Also: the default with two more initialisations / data orders on the same data (`r8_ts1/2`: the noise yardstick for single runs), LoRA on an fp32 base (to compare with full fine-tuning at equal precision), training on full sentences only (4 epochs of the 4.9k sentences ≈ 600 steps), a 2-epoch schedule, and **full fine-tuning** (fp32 weights and AdamW, lr 2e-5, same 600 steps). Memory: the maximum of the MPS driver allocation over the training steps (includes the allocator cache); time: training only (dev evaluations excluded).
""")
C(r"""
rows = []
for d in sorted((R / 'lora').glob('B1_*/seed-0/fold-0/info.json')) + [R / 'lora/B2/seed-0/fold-0/info.json']:
    if not d.exists():
        continue
    i = json.load(open(d)); c = i['config']; name = d.parts[-4]
    rows.append({'run': name, 'method': 'full FT' if c.get('full') else 'LoRA', 'r': c.get('r', 8) if not c.get('full') else '-',
                 'modules': '-' if c.get('full') else ('attn+MLP' if 'up_proj' in c.get('target_modules', []) else 'attn'),
                 'lr': f"{c['lr']:.0e}", 'batch': c['batch_size'], 'base': i.get('base_dtype', '').replace('torch.', ''),
                 'data': 'sentences' if i['sentences_only'] else 'phrases', 'steps': i['steps'], 'train seed': i.get('train_seed'),
                 'trainable params': i['trainable_params'], '% of model': 100 * i['trainable_params'] / i['all_params'],
                 'best dev acc': i['best_dev_acc'], 'best step': i['best_step'], 'train time (s)': i['train_time_s'],
                 's per 1k examples': 1000 * i['train_time_s'] / (i['steps'] * c['batch_size']), 'peak memory (GB)': i['peak_mem_gb']})
b1 = pd.DataFrame(rows).set_index('run')
display(b1[['method', 'r', 'modules', 'lr', 'batch', 'base', 'data', 'steps', 'train seed', 'trainable params', 'best dev acc',
            'train time (s)', 's per 1k examples', 'peak memory (GB)']].round(4))
fig, ax = plt.subplots(figsize=(6, 3.4))
for run, row in b1[b1['steps'].isin([150, 300, 600, 2400]) | (b1.index == 'B1_bs64')].iterrows():
    col = 'C3' if row['method'] == 'full FT' else {8: 'C2', 32: 'C0', 64: 'C1'}[row['batch']]
    ax.scatter(row['peak memory (GB)'], row['best dev acc'], color=col, marker='s' if row['base'] == 'float32' else 'o')
ax.set_xlabel('peak memory (GB)'); ax.set_ylabel('best dev accuracy (seed 0, fold 0)')
ax.set_title('same budget of ~19k examples. green/blue/orange: LoRA batch 8/32/64; red: full FT; squares: fp32 base', fontsize=8)
plt.tight_layout(); plt.show()
noise = b1.loc[[n for n in ['B1_r8', 'B1_r8_ts1', 'B1_r8_ts2'] if n in b1.index], 'best dev acc']
print(f'default config over 3 initialisations: {noise.values.round(4)}, range {noise.max() - noise.min():.4f}')
""")
C(r"""
# Training curves (dev accuracy and dev NLL) for the main variants
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
for name in ['B1_r8', 'B1_r8_ts1', 'B1_r8_fp32', 'B1_full', 'B1_r8_sentences', 'B1_r8_2ep']:
    f = R / 'lora' / name / 'seed-0/fold-0/info.json'
    if not f.exists():
        continue
    cv = json.load(open(f))['curve']
    steps = [c['step'] for c in cv]
    axs[0].plot(steps, [c['dev_acc'] for c in cv], marker='.', label=name.replace('B1_', ''))
    l, = axs[1].plot(steps, [c['dev_nll_2class'] for c in cv], marker='.', label=name.replace('B1_', '') + ' dev')
    axs[1].plot(steps, [c['train_loss'] for c in cv], ls=':', color=l.get_color(), label=name.replace('B1_', '') + ' train')
axs[0].set_ylabel('dev accuracy'); axs[1].set_ylabel('loss (dev: NLL of 2 labels; train: CE)')
for a in axs: a.set_xlabel('step')
axs[1].legend(fontsize=7); plt.tight_layout(); plt.show()
""")
T('2b')

# ------------------------------------------------------------------------------------------------------------------ 3
M(r"""
## 3. Comparisons

Final systems, 3 seeds × 5 folds:
- `C_qwen0.5b_0shot` (all phrases), `C_qwen0.5b_k4` (full sentences; new demonstration draws, not those of section 1d), `C_qwen1.5b_0shot`, `C_qwen1.5b_k4` (full sentences). A k = 4 prompt is ~30× longer than an average SST phrase, so the few-shot and 1.5B systems are scored on full sentences only.
- `B2_lora`: Qwen2.5-0.5B + LoRA (r 8, q/k/v/o, lr 2e-4, batch 32, 1 epoch, best dev checkpoint), one adapter per seed and fold, scored on all phrases.
- From P1: `mlp_tfidf` (best P1 system, phrase-level only: P1 did not store sentence-level scores). From P2: `lstm_ft` (best), `pool_ft`.
""")
C(r"""
SYSTEMS = {'P1 MLP + TF-IDF': 'P1:mlp_tfidf', 'P2 embed-and-pool': 'P2:pool_ft', 'P2 LSTM': 'P2:lstm_ft',
           'Qwen0.5B 0-shot': 'C_qwen0.5b_0shot', 'Qwen0.5B k=4': 'C_qwen0.5b_k4', 'Qwen1.5B 0-shot': 'C_qwen1.5b_0shot',
           'Qwen1.5B k=4': 'C_qwen1.5b_k4', 'Qwen0.5B + LoRA': 'B2_lora'}
SYSTEMS = {k: v for k, v in SYSTEMS.items() if ':' in v or (A.SCORE_DIRS['P3'] / f'{v}.json').exists()}
rows = []
for k, n in SYSTEMS.items():
    row = {'system': k}
    for lvl, sc in [('phrases', 'accuracies'), ('sentences', 'sentence_accuracies')]:
        try:
            a = A.scores(n, sc)
            if a.size:
                row |= {lvl: a.mean(), f'{lvl} fold sd': a.std(axis=1, ddof=1).mean(), f'{lvl} seed sd': a.mean(1).std(ddof=1)}
        except (KeyError, IndexError):
            pass
    rows.append(row)
display(pd.DataFrame(rows).set_index('system').round(4))

COLORS = {k: f'C{i}' for i, k in enumerate(SYSTEMS)}
fig, axs = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
for ax, (lvl, sc) in zip(axs, [('phrases', 'accuracies'), ('sentences', 'sentence_accuracies')]):
    for x, (k, n) in enumerate(SYSTEMS.items()):
        try:
            a = A.scores(n, sc)
        except (KeyError, IndexError):
            continue
        if not a.size:
            continue
        ax.scatter(np.full(a.size, x) + np.random.default_rng(0).uniform(-.15, .15, a.size), a.flatten(), s=10, alpha=.6, color=COLORS[k])
        ax.plot([x - .3, x + .3], [a.mean()] * 2, 'k-')
    ax.set_xticks(range(len(SYSTEMS))); ax.set_xticklabels(list(SYSTEMS), rotation=35, ha='right', fontsize=8)
    ax.set_title(f'{lvl}: fold accuracies (3 seeds x 5 folds; empty = not scored at this level)', fontsize=9)
plt.tight_layout(); plt.show()
""")
C(r"""
# 3a. Primary comparisons (decided before the runs), then exploratory ones
primary = [('P2:lstm_ft', 'B2_lora'), ('P2:lstm_ft', 'C_qwen0.5b_0shot'), ('C_qwen0.5b_0shot', 'B2_lora')]
print('PRIMARY'); display(pd.concat([cv_compare(primary, 'accuracies'), cv_compare(primary, 'sentence_accuracies')]))
explor_s = [('C_qwen0.5b_0shot', 'C_qwen0.5b_k4'), ('C_qwen0.5b_0shot', 'C_qwen1.5b_0shot'), ('C_qwen1.5b_0shot', 'C_qwen1.5b_k4'),
            ('C_qwen1.5b_k4', 'B2_lora'), ('P2:lstm_ft', 'C_qwen1.5b_k4')]
explor_p = [('P1:mlp_tfidf', 'B2_lora'), ('P1:mlp_tfidf', 'C_qwen0.5b_0shot')]
print('EXPLORATORY'); display(pd.concat([cv_compare(explor_s, 'sentence_accuracies'), cv_compare(explor_p, 'accuracies')]))
""")
T('3a')

M(r"""
### 3b. Where do the systems differ? Fragments vs full sentences, by length

Accuracy by phrase length in words, separately for *fragments* (phrases that are part of a longer sentence) and full sentences (all seeds and folds).
""")
C(r"""
BINS, LABELS = [0, 1, 2, 4, 8, 16, 100], ['1', '2', '3-4', '5-8', '9-16', '17+']
def frame(ids, pred):
    return pd.DataFrame({'len': [len(train[i][0].split()) for i in ids], 'correct': pred == gold[ids],
                         'kind': np.where(is_sentence[ids], 'sentence', 'fragment')})
def by_length_p3(name):
    return pd.concat([frame(np.array(x['ids']), np.array(x['pred'])) for x in res(name)['runs']])
def by_length_p2(name):
    return pd.concat([frame(np.array(folds[x['seed']][x['fold']]), np.argmax(x['val_logprobs'], 1))
                      for x in json.load(open(f'../part2/results/p2_group42/{name}/details.json'))])
dfs = {'P2 LSTM': by_length_p2('lstm_ft'), 'Qwen0.5B 0-shot': by_length_p3('C_qwen0.5b_0shot'), 'Qwen0.5B + LoRA': by_length_p3('B2_lora')}
for k, df in dfs.items():
    df['length'] = pd.cut(df['len'], BINS, labels=LABELS)
tab = pd.concat({k: df.groupby(['kind', 'length'], observed=True)['correct'].mean() for k, df in dfs.items()}, axis=1)
tab.insert(0, 'share of all phrases', dfs['P2 LSTM'].groupby(['kind', 'length'], observed=True).size() / len(dfs['P2 LSTM']))
display(tab.round(3))
pd.concat({k: df.groupby('kind')['correct'].mean() for k, df in dfs.items()}, axis=1).round(3)
""")
T('3b')

M(r"""
### 3c. Label efficiency: LoRA with 10% of the labelled data

LoRA trained on exactly the 10% subsets of P2's `@0.1` runs (same sentences, same dev split; up to 5 epochs, best dev checkpoint), seed 0. Compared fold by fold with P2's LSTM and embed-and-pool on the same subsets, and with the 0-shot model (no labels at all).
""")
C(r"""
if (A.SCORE_DIRS['P3'] / 'B3_lora@0.1.json').exists():
    pairs = [('P2:lstm_ft@0.1', 'B3_lora@0.1'), ('P2:pool_ft@0.1', 'B3_lora@0.1'), ('P2:lstm_ft', 'B3_lora@0.1'),
             ('C_qwen0.5b_0shot', 'B3_lora@0.1'), ('B3_lora@0.1', 'B2_lora')]
    display(pd.concat([cv_compare(pairs, 'accuracies', seeds=1), cv_compare(pairs, 'sentence_accuracies', seeds=1)]))
    n_lab = {n: np.mean([json.load(open(f))['n_train'] for f in (R / 'lora' / n).glob('seed-0/fold-*/info.json')]) for n in ['B3_frac0.1', 'B2']}
    print('labelled training phrases per fold (seed 0):', {k: round(v) for k, v in n_lab.items()})
""")
T('3c')

M(r"""
### 3d. Resources

Inference speed is measured on the same 872 held-out sentences for every system (LLMs on the M5 Max GPU in fp32, P2 on its CPU); training cost from the runs above; labelled data = training examples per fold.
""")
C(r"""
RB = R / 'robust'
def rob_runs(st, sysname):
    return [json.load(open(f)) for f in sorted(RB.glob(f'{st}__{sysname}__seed*.json'))]
def speed(sysname):
    r = rob_runs('heldout', sysname)
    return np.mean([x['n_items'] / x['time_s'] for x in r]) if r else np.nan
def lora_cost(name):
    infos = [json.load(open(f)) for f in (R / 'lora' / name).glob('seed-*/fold-*/info.json')]
    return np.mean([i['train_time_s'] for i in infos]) if infos else np.nan
p2_params = {}
for n in ['lstm_ft', 'pool_ft']:
    import torch
    sd = torch.load(f'../part2/results/p2_group42/final/{n}/seed-0.pt', map_location='cpu')
    p2_params[n] = sum(v.numel() for k, v in sd.items() if 'embedding' not in k)
res_rows = [
    {'system': 'P2 embed-and-pool', 'labelled examples': '~49k phrases', 'trainable params': p2_params['pool_ft'], 'held-out sent/s': speed('p2_pool_ft')},
    {'system': 'P2 LSTM', 'labelled examples': '~49k phrases', 'trainable params': p2_params['lstm_ft'], 'held-out sent/s': speed('p2_lstm_ft')},
    {'system': 'Qwen0.5B 0-shot', 'labelled examples': 0, 'trainable params': 0, 'held-out sent/s': speed('qwen0.5b_0shot')},
    {'system': 'Qwen0.5B k=4', 'labelled examples': 8, 'trainable params': 0, 'held-out sent/s': speed('qwen0.5b_k4')},
    {'system': 'Qwen0.5B + LoRA', 'labelled examples': '~49k phrases', 'trainable params': 1_081_344, 'held-out sent/s': speed('lora'),
     'train time per adapter (s)': lora_cost('B2')},
    {'system': 'Qwen0.5B + LoRA @10%', 'labelled examples': '~4.7k phrases', 'trainable params': 1_081_344, 'held-out sent/s': speed('lora'),
     'train time per adapter (s)': lora_cost('B3_frac0.1')},
    {'system': 'Qwen1.5B 0-shot', 'labelled examples': 0, 'trainable params': 0, 'held-out sent/s': speed('qwen1.5b_0shot')},
    {'system': 'Qwen1.5B k=4', 'labelled examples': 8, 'trainable params': 0, 'held-out sent/s': speed('qwen1.5b_k4')},
]
rt = pd.DataFrame(res_rows).set_index('system')
display(rt.round(1))
held_acc = {'P2 embed-and-pool': 'p2_pool_ft', 'P2 LSTM': 'p2_lstm_ft', 'Qwen0.5B 0-shot': 'qwen0.5b_0shot', 'Qwen0.5B k=4': 'qwen0.5b_k4',
            'Qwen0.5B + LoRA': 'lora', 'Qwen1.5B 0-shot': 'qwen1.5b_0shot', 'Qwen1.5B k=4': 'qwen1.5b_k4'}
fig, ax = plt.subplots(figsize=(6, 3.4))
for k, v in held_acc.items():
    r = rob_runs('heldout', v)
    a = np.mean([np.mean(np.argmax(x['logp'], 1) == held_gold) for x in r])
    ax.scatter(rt.loc[k, 'held-out sent/s'], a); ax.annotate(f"{k} ({rt.loc[k, 'labelled examples']} labels)", (rt.loc[k, 'held-out sent/s'], a), fontsize=7, xytext=(4, -3), textcoords='offset points')
ax.set_xscale('log'); ax.set_xlabel('held-out sentences per second (log; P2 on CPU, LLMs on GPU fp32)'); ax.set_ylabel('held-out accuracy')
plt.tight_layout(); plt.show()
""")
T('3d')

M(r"""
### 3e. Held-out set

The 872 SST-2 validation sentences, used only now. Few-shot: 3 demonstration draws from all of train; LoRA: 3 adapters trained on all of train minus a 10% dev split of sentence groups; P2: its 3 retrained seeds; P1: one run. Intervals: difference to the P2 LSTM, bootstrap over runs and items (two-level).
""")
C(r"""
def held_correct(sysname):
    if sysname == 'P1:mlp_tfidf':
        p = json.load(open('../part1/p1_heldout_predictions.json'))
        return (np.array([x['pred'] for x in p]) == held_gold)[None, :]
    return np.array([np.argmax(x['logp'], 1) == held_gold for x in rob_runs('heldout', sysname)])
HELD = {'P1 MLP+TF-IDF': 'P1:mlp_tfidf', 'P2 pool': 'p2_pool_ft', 'P2 LSTM': 'p2_lstm_ft', 'Qwen0.5B 0-shot': 'qwen0.5b_0shot',
        'Qwen0.5B k=4': 'qwen0.5b_k4', 'Qwen0.5B + LoRA': 'lora', 'Qwen1.5B 0-shot': 'qwen1.5b_0shot', 'Qwen1.5B k=4': 'qwen1.5b_k4'}
ref = held_correct('p2_lstm_ft')
rows = []
for k, n in HELD.items():
    c = held_correct(n)
    if not c.size:
        continue
    row = {'system': k, 'runs': len(c), 'accuracy': c.mean(), 'per run': ', '.join(f'{x:.3f}' for x in c.mean(1))}
    if n != 'p2_lstm_ft':
        d, lo, hi = A.two_level_bootstrap(ref, c, n=4000)
        row |= {'vs P2 LSTM': d, '95% low': lo, '95% high': hi}
    rows.append(row)
display(pd.DataFrame(rows).set_index('system').round(4))
# direct comparisons between LLM systems (same items, runs and items resampled)
rows = []
for a, b in [('qwen0.5b_0shot', 'lora'), ('qwen0.5b_0shot', 'qwen0.5b_k4'), ('qwen0.5b_0shot', 'qwen1.5b_0shot'), ('lora', 'qwen1.5b_k4')]:
    d, lo, hi = A.two_level_bootstrap(held_correct(a), held_correct(b), n=4000)
    rows.append({'A': nm(a), 'B': nm(b), 'B - A': d, '95% low': lo, '95% high': hi})
pd.DataFrame(rows).round(4)
""")
T('3e')

# ------------------------------------------------------------------------------------------------------------------ 4
M(r"""
## 4. Robustness: what can the LLMs do that P1/P2 could not?

**Label efficiency** (sections 1 and 3c) is the first answer: a 0-shot LLM needs no labelled data. The second candidate: robustness to inputs unlike the training data, since an LLM has seen far more (and more varied) text than SST. Test sets (`robust.py`; all in SST format: lowercased, Penn-Treebank tokenised, so that only the content differs from what the systems were trained or prompted on):
- **OOD 1, IMDb** (1,000 test reviews, 500 per class): the same domain (movies), but reviews by users instead of critics' snippets, informal, ~10× longer. Reviews over 256 tokens keep their first and last 128 tokens (the verdict is often at the end).
- **OOD 2, Yelp** (1,000 test reviews of ≤ 40 words, English, 500 per class): another domain (restaurants, shops, services) at a length close to SST, so domain shift is not confounded with length.
- **Paraphrases** of the 872 held-out sentences, from two paraphrasers: back-translation through German (Marian MT, not an LLM) and Qwen2.5-1.5B-Instruct (an LLM, but the same family as our Qwen classifiers: a confound we report).
- **Typos** (our own stress test): one character error (neighbour swap, deletion, insertion or substitution of a keyboard neighbour) in 10% / 20% of the held-out words with ≥ 4 letters (≈ 5% / 10% of all tokens), and a *targeted* version with a typo in every opinion word (Hu & Liu's lexicon) of ≥ 4 letters, since random typos rarely hit the few words that carry the sentiment. Motivation: real user text has typos, and the two kinds of model see a typo differently: an LLM's byte-level BPE splits a misspelled word into known subwords, while P2 looks the word up in a fixed word table, where it is `<unk>` unless fastText happens to know that misspelling.

Systems: Qwen-0.5B 0-shot, k = 4 (3 draws), LoRA (3 final adapters), Qwen-1.5B 0-shot and k = 4, and the final P2 systems (3 seeds each). P2's embeddings are frozen fastText vectors, so a word not in its table gets its fastText vector (`p2wrap.py`): P2 is penalised only for what it learnt, not for a fixed vocabulary; words without a fastText vector are `<unk>`, as in P2.

### 4a. Accuracy across the test sets; out-of-domain data
""")
C(r"""
SYS = {'P2 pool': 'p2_pool_ft', 'P2 LSTM': 'p2_lstm_ft', 'Qwen0.5B 0-shot': 'qwen0.5b_0shot', 'Qwen0.5B k=4': 'qwen0.5b_k4',
       'Qwen0.5B + LoRA': 'lora', 'Qwen1.5B 0-shot': 'qwen1.5b_0shot', 'Qwen1.5B k=4': 'qwen1.5b_k4'}
SETS = {'held-out': 'heldout', 'IMDb': 'imdb', 'Yelp': 'yelp', 'paraphr. (MT)': 'para_bt', 'paraphr. (LLM)': 'para_llm',
        'typos 10%': 'typo10', 'typos 20%': 'typo20', 'typos in opinion words': 'typo_sent'}
def rob_items(st):
    return json.load(open(RB / 'sets' / f'{st}.json'))['items']
def rob_correct(st, sysname):
    g = np.array([x['label'] for x in rob_items(st)])
    return np.array([np.argmax(x['logp'], 1) == g for x in rob_runs(st, sysname)])
acc = pd.DataFrame({k: {sk: (rob_correct(st, v).mean() if rob_runs(st, v) else np.nan) for sk, st in SETS.items()} for k, v in SYS.items()}).T
print('accuracy (mean over runs)'); display(acc.round(3))
print('change vs held-out (points)'); display((100 * acc.sub(acc['held-out'], axis=0)).drop(columns='held-out').round(1))
fig, ax = plt.subplots(figsize=(10, 3.4))
for i, k in enumerate(acc.index):
    ax.plot(range(len(acc.columns)), acc.loc[k].values, marker='o', label=k, color=f'C{i}', ls='-' if 'P2' in k else '--')
ax.set_xticks(range(len(acc.columns))); ax.set_xticklabels(acc.columns, fontsize=8); ax.set_ylabel('accuracy'); ax.legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.show()
""")
C(r"""
# Does the LLM hold up better than the P2 LSTM? Difference in differences of the drop vs held-out (points), 95% bootstrap
rows = []
for k in ['Qwen0.5B 0-shot', 'Qwen0.5B + LoRA', 'Qwen1.5B k=4']:
    for sk, st in list(SETS.items())[1:]:
        if not rob_runs(st, SYS[k]):
            continue
        d, lo, hi = A.did_bootstrap(rob_correct('heldout', 'p2_lstm_ft'), rob_correct(st, 'p2_lstm_ft'),
                                    rob_correct('heldout', SYS[k]), rob_correct(st, SYS[k]), paired_sets=st not in ('imdb', 'yelp'), n=2000)
        rows.append({'system (vs P2 LSTM)': k, 'set': sk, 'drop difference (pts)': 100 * d, '95% low': 100 * lo, '95% high': 100 * hi})
did = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(8, 3.6))
sets_ = list(dict.fromkeys(did['set']))
for j, k in enumerate(dict.fromkeys(did['system (vs P2 LSTM)'])):
    d = did[did['system (vs P2 LSTM)'] == k]
    y = np.array([sets_.index(x) for x in d['set']]) + (j - 1) * 0.22
    ax.errorbar(d['drop difference (pts)'], y, xerr=[d['drop difference (pts)'] - d['95% low'], d['95% high'] - d['drop difference (pts)']],
                fmt='o', label=k, capsize=2)
ax.axvline(0, color='k', lw=1); ax.set_yticks(range(len(sets_))); ax.set_yticklabels(sets_); ax.invert_yaxis()
ax.set_xlabel('drop difference vs P2 LSTM (points; > 0: smaller drop than the LSTM), 95% bootstrap'); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
display(did.pivot(index='set', columns='system (vs P2 LSTM)', values='drop difference (pts)').round(1))
display(did.round(1))
""")
C(r"""
# Prediction bias under shift (share predicted positive; gold is 50% on IMDb/Yelp, 51% on held-out) and the neutral instruction
bias = pd.DataFrame({k: {sk: np.mean([(np.argmax(x['logp'], 1) == 1).mean() for x in rob_runs(st, v)]) if rob_runs(st, v) else np.nan
                         for sk, st in SETS.items()} for k, v in SYS.items()}).T
display(bias.round(3))
neutral = {k: {sk: rob_correct(st, v).mean() for sk, st in [('IMDb', 'imdb'), ('Yelp', 'yelp')] if rob_runs(st, v)}
           for k, v in {'Qwen0.5B 0-shot (movie)': 'qwen0.5b_0shot', 'Qwen0.5B 0-shot (neutral)': 'qwen0.5b_0shot_neutral',
                        'Qwen1.5B 0-shot (movie)': 'qwen1.5b_0shot', 'Qwen1.5B 0-shot (neutral)': 'qwen1.5b_0shot_neutral'}.items()}
pd.DataFrame(neutral).T.round(3)
""")
C(r"""
# IMDb by length: is the drop about length/truncation or about the domain?
im = rob_items('imdb'); cut = np.array([x['cut'] for x in im]); L = np.array([x['tokens'] for x in im])
rows = {}
for k, v in SYS.items():
    c = rob_correct('imdb', v).mean(0) if rob_runs('imdb', v) else None
    if c is not None:
        rows[k] = {'<= 128 tokens': c[L <= 128].mean(), '129-256': c[(L > 128) & (L <= 256)].mean(), '> 256 (head+tail)': c[cut].mean()}
print('items per bin:', (L <= 128).sum(), ((L > 128) & (L <= 256)).sum(), cut.sum())
pd.DataFrame(rows).T.round(3)
""")
T('4a')

M(r"""
### 4b. Paraphrases: how good are they, and what do they change?

A paraphrase test is only as good as its paraphrases. We measure how much the wording changed, judge 50 random changed pairs per paraphraser (`para_check.csv`: does the paraphrase keep the meaning and the sentiment?), and report consistency (same prediction before and after, the tutorial's measure) on the items whose words changed, next to the accuracy change.
""")
C(r"""
for st in ['para_bt', 'para_llm']:
    it = rob_items(st)
    kept = np.array([len(set(x['text'].split()) & set(x['orig'].split())) / len(set(x['orig'].split())) for x in it])
    same = np.array([x['text'].split() == x['orig'].split() for x in it])
    print(f"{st}: share of the original's word types kept {kept.mean():.2f} (median {np.median(kept):.2f}); "
          f"unchanged {same.sum()}; length {np.mean([len(x['text'].split()) for x in it]):.1f} vs {np.mean([len(x['orig'].split()) for x in it]):.1f} words")
if Path('para_check.csv').exists():
    chk = pd.read_csv('para_check.csv')
    display(chk.groupby(['paraphraser', 'judgement']).size().unstack(fill_value=0) if 'paraphraser' in chk else chk['judgement'].value_counts())
display(pd.DataFrame([{'original': x['orig'], 'back-translation': y['text'], 'Qwen paraphrase': z['text']}
                      for x, y, z in list(zip(rob_items('para_bt'), rob_items('para_bt'), rob_items('para_llm')))[:6]]))
""")
C(r"""
def consistency(st):
    items = rob_items(st)
    changed = np.array([x['text'].split() != x['orig'].split() for x in items])
    rows = {}
    for k, v in SYS.items():
        r0, r1 = rob_runs('heldout', v), rob_runs(st, v)
        if not r0 or not r1:
            continue
        p0 = np.array([np.argmax(x['logp'], 1) for x in r0]); p1 = np.array([np.argmax(x['logp'], 1) for x in r1])
        c0 = (p0 == held_gold)[:, changed]; flip = (p0 != p1)[:, changed]
        rows[k] = {'changed items': changed.sum(), 'same prediction (changed items)': 1 - flip.mean(),
                   # conditioned on the original prediction: a more accurate system has fewer wrong items to flip
                   'P(flip | originally correct)': flip[c0].mean(), 'P(flip | originally wrong)': flip[~c0].mean(),
                   'accuracy change (all items, pts)': 100 * ((p1 == held_gold).mean() - (p0 == held_gold).mean())}
    return pd.DataFrame(rows).T.round(3)
cons = pd.concat({st: consistency(st) for st in ['para_bt', 'para_llm', 'typo10', 'typo20', 'typo_sent']})
display(cons[['same prediction (changed items)', 'P(flip | originally correct)', 'P(flip | originally wrong)']].unstack(0).round(3))
""")
T('4b')

M(r"""
### 4c. Typos and the vocabulary
""")
C(r"""
unk = {sk: {k: np.mean([x['unk_share'] for x in rob_runs(st, v)]) for k, v in [('P2 LSTM', 'p2_lstm_ft'), ('P2 pool', 'p2_pool_ft')]}
       for sk, st in SETS.items() if rob_runs(st, 'p2_lstm_ft')}
print('share of tokens that P2 sees as <unk> (after giving new words their fastText vector)'); display(pd.DataFrame(unk).round(4))
""")
T('4c')

M(r"""
### 4d. Instruction paraphrases

Two close paraphrases of the `base` instruction (same content and labels), for the 0-shot model and for the LoRA adapters, which were trained with the exact `base` wording: does fine-tuning make the model brittle to the instruction? And does the model use the instruction at all: a generic system prompt ("You are a helpful assistant.") and an *inverted* instruction (answer with the wrong label).
""")
C(r"""
rows = {}
for k, base in [('Qwen0.5B 0-shot', 'qwen0.5b_0shot'), ('Qwen0.5B + LoRA', 'lora')]:
    p0 = np.array([np.argmax(x['logp'], 1) for x in rob_runs('heldout', base)])
    for var in ['para1', 'para2', 'assistant', 'inverted']:
        if not rob_runs('heldout', f'{base}_{var}'):
            continue
        p1 = np.array([np.argmax(x['logp'], 1) for x in rob_runs('heldout', f'{base}_{var}')])
        lp1 = np.array([np.array(x['logp']) for x in rob_runs('heldout', f'{base}_{var}')])
        auc1 = np.mean([A.auc(l[:, 1] - l[:, 0], held_gold) for l in lp1])
        rows[f'{k}, {var}'] = {'accuracy base wording': (p0 == held_gold).mean(), 'accuracy': (p1 == held_gold).mean(),
                               'same prediction': (p0 == p1).mean(), 'predicted positive': (p1 == 1).mean(), 'AUC': auc1}
display(pd.DataFrame(rows).T.round(4))
# is LoRA's smaller drop under the instruction paraphrases decided? (difference in differences, same items)
rows = []
for var in ['para1', 'para2']:
    d, lo, hi = A.did_bootstrap(held_correct('qwen0.5b_0shot'), held_correct(f'qwen0.5b_0shot_{var}'),
                                held_correct('lora'), held_correct(f'lora_{var}'), paired_sets=True, n=4000)
    rows.append({'paraphrase': var, 'LoRA drop minus 0-shot drop (pts)': 100 * d, '95% low': 100 * lo, '95% high': 100 * hi})
display(pd.DataFrame(rows).round(1))
# and across the four instructions of section 1c (seed-0 folds)
ins = {'base': 'A1_base', 'persona': 'A2_persona', 'detailed': 'A2_detailed', 'minimal': 'A2_minimal'}
P = {k: flat(v) for k, v in ins.items()}
pd.DataFrame({a: {b: (P[a] == P[b]).mean() for b in ins} for a in ins}).round(3)
""")
T('4d')

M(r"""
### 4e. Summary: what can the LLMs do that P1/P2 could not?
""")
T('4sum')

# ------------------------------------------------------------------------------------------------------------------ 5
M(r"""
## 5. Avoiding misleading users (with our extra mile: selective prediction, tested)

Ideas (other than collecting training data for the specific shift):
1. **Selective prediction**: answer only when confident, otherwise defer to a human or say "unsure" (worked out below).
2. **Recalibration**: fit the decision threshold (or a temperature) on a little labelled data of the target domain, or contextual calibration with content-free inputs (Zhao et al., 2021); section 1 shows how much a shifted threshold costs.
3. **Agreement across prompts**: ensemble several instruction paraphrases or demonstration draws, and flag inputs where they disagree (tested below: where three instruction wordings disagree, the 0-shot model is much more often wrong).
4. **Input normalisation**: spelling correction before classification, against typos.
5. **Telling the user the scope**: e.g. "trained on movie-review snippets".

**Selective prediction.** The LLM gives a probability per label, so a confidence comes for free; P2's softmax does too, so the question is whether the LLM's confidence is *better*: does it rank its errors below its correct answers, also under shift? The threshold is chosen on cross-validation data (the target coverage 90% on the CV sentence-level predictions), never on the test set, and then applied to held-out and the shifted sets: we report the realised coverage and the accuracy on the answered items, AUROC of confidence → correct, and calibration (expected calibration error, Brier score).
""")
C(r"""
def conf_correct(st, sysname, run=None):
    rs = rob_runs(st, sysname); g = np.array([x['label'] for x in rob_items(st)])
    lp = np.concatenate([np.array(x['logp']) for x in rs]); gg = np.tile(g, len(rs))
    return np.abs(lp[:, 1] - lp[:, 0]), lp.argmax(1) == gg, np.exp(lp.max(1)), np.exp(lp[np.arange(len(gg)), gg])

def cv_threshold(name, coverage=0.9):
    'margin threshold that answers `coverage` of the CV full sentences (all seeds/folds of a final C/B2 system)'
    r = res(name); m = []
    for x in r['runs']:
        lp = np.array(x['logp']); ids = np.array(x['ids'])
        m.append(np.abs(lp[:, 1] - lp[:, 0])[is_sentence[ids]])
    return np.quantile(np.concatenate(m), 1 - coverage)

def p2_cv_threshold(name, coverage=0.9):
    m = []
    for x in json.load(open(f'../part2/results/p2_group42/{name}/details.json')):
        lp = np.array(x['val_logprobs']); s = np.array(x['val_is_sentence'])
        m.append(np.abs(lp[:, 1] - lp[:, 0])[s])
    return np.quantile(np.concatenate(m), 1 - coverage)

SEL = {'P2 LSTM': ('p2_lstm_ft', lambda: p2_cv_threshold('lstm_ft')), 'Qwen0.5B 0-shot': ('qwen0.5b_0shot', lambda: cv_threshold('C_qwen0.5b_0shot')),
       'Qwen0.5B + LoRA': ('lora', lambda: cv_threshold('B2_lora'))}
rows = []
for k, (v, thr) in SEL.items():
    try:
        t = thr()
    except FileNotFoundError:
        continue
    for sk, st in SETS.items():
        if not rob_runs(st, v):
            continue
        m, c, conf, pg = conf_correct(st, v)
        ans = m >= t
        bins = np.minimum(((conf - 0.5) / 0.05).astype(int), 9)
        ece = sum(abs(c[bins == b].mean() - conf[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
        rows.append({'system': k, 'set': sk, 'accuracy (all)': c.mean(), 'coverage at CV threshold': ans.mean(),
                     'accuracy (answered)': c[ans].mean(), 'AUROC conf->correct': A.auc(m, c.astype(int)),
                     'ECE': ece, 'Brier': ((1 - pg) ** 2).mean()})
sel = pd.DataFrame(rows).set_index(['set', 'system'])
for col in ['coverage at CV threshold', 'accuracy (answered)', 'AUROC conf->correct', 'ECE', 'Brier']:
    print(col); display(sel[col].unstack().round(3))
# is the LLM's confidence a better error detector than P2's? paired bootstrap of the AUROC difference (same items)
rows = []
for k in ['Qwen0.5B 0-shot', 'Qwen0.5B + LoRA']:
    for sk, st in SETS.items():
        if not rob_runs(st, SEL[k][0]):
            continue
        g = np.array([x['label'] for x in rob_items(st)])
        def cc(v):
            lp = np.array([np.array(x['logp']) for x in rob_runs(st, v)])
            return np.abs(lp[..., 1] - lp[..., 0]), lp.argmax(-1) == g
        ca, ka = cc('p2_lstm_ft'); cb, kb = cc(SEL[k][0])
        d, lo, hi = A.auroc_diff_bootstrap(ca, ka, cb, kb, n=1000)
        rows.append({'system (vs P2 LSTM)': k, 'set': sk, 'AUROC difference': d, '95% low': lo, '95% high': hi})
pd.DataFrame(rows).round(3)
""")
C(r"""
# Reliability diagram on held-out and IMDb
fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
for ax, st in zip(axs, ['heldout', 'imdb']):
    for k, (v, _) in SEL.items():
        if not rob_runs(st, v):
            continue
        _, c, conf, _ = conf_correct(st, v)
        edges = np.quantile(conf, np.linspace(0, 1, 9)); idx = np.clip(np.searchsorted(edges, conf, side='right') - 1, 0, 7)
        xs = [conf[idx == b].mean() for b in range(8) if (idx == b).any()]; ys = [c[idx == b].mean() for b in range(8) if (idx == b).any()]
        ax.plot(xs, ys, marker='o', label=k)
    ax.plot([0.5, 1], [0.5, 1], 'k:', lw=1); ax.set_title(st); ax.set_xlabel('confidence (8 equal-mass bins; ECE above uses 10 equal-width bins)'); ax.set_ylabel('accuracy')
axs[0].legend(fontsize=8); plt.tight_layout(); plt.show()
""")
C(r"""
# Risk-coverage: accuracy of the answered items when answering the most confident first; AURC = mean error rate over coverages
fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
aurc = {}
for ax, (sk, st) in zip(axs, [('held-out', 'heldout'), ('IMDb', 'imdb')]):
    for k, (v, _) in SEL.items():
        m, c, _, _ = conf_correct(st, v)
        cov, acc_c, a = A.risk_coverage(m, c)
        ax.plot(cov, acc_c, label=k); aurc[(sk, k)] = a
    ax.set_title(sk); ax.set_xlabel('coverage (share answered)'); ax.set_xlim(0.3, 1)
axs[0].set_ylabel('accuracy of answered items'); axs[0].legend(fontsize=8); plt.tight_layout(); plt.show()
print('AURC (lower is better):', {f'{a} / {b}': round(v, 4) for (a, b), v in aurc.items()})
# idea 3: disagreement between instruction wordings flags hard items (0-shot, held-out)
P0 = [np.argmax(rob_runs('heldout', v)[0]['logp'], 1) for v in ['qwen0.5b_0shot', 'qwen0.5b_0shot_para1', 'qwen0.5b_0shot_para2']]
agree = (P0[0] == P0[1]) & (P0[0] == P0[2])
print(f'0-shot, 3 instruction wordings agree on {agree.sum()} of 872 held-out sentences: accuracy {np.mean(P0[0][agree] == held_gold[agree]):.3f} '
      f'there, {np.mean(P0[0][~agree] == held_gold[~agree]):.3f} on the {(~agree).sum()} where they disagree')
""")
T('5')

M(r"""
## 6. Costs and broader impact
""")
T('6')

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata = {"kernelspec": {"display_name": "NLP1 (.venv)", "language": "python", "name": "nlp1"}}
nbf.write(nb, OUT)
print("wrote", OUT, len(cells), "cells")
