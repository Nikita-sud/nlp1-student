"""Written conclusions for p3_group42.ipynb (inserted by make_notebook.py). Numbers refer to the outputs above them.
Accuracies in section 1 are sentence-level on the seed-0 folds (6,885 sentences)."""
TEXT = {}

TEXT["key"] = r"""
**Key results** (details and tests in the sections):
- **Prompting** (Qwen2.5-0.5B-Instruct): answering with the label word works (0.902 on sentences without training); letters fail through a letter bias. No decided gain from demonstrations for the 0.5B model (they do help 1.5B: 0.949); sampling only lowers accuracy (it samples the model's own uncertainty).
- **LoRA** (1.08M trainable parameters, 0.22%): rank barely matters; full fine-tuning is +0.2 points for 1.6× the memory at equal precision.
- **Comparisons** (3 seeds × 5 folds, same as P1/P2): LoRA 0.936 phrases / 0.940 sentences vs P2 LSTM 0.869 / 0.839; 0-shot ties the LSTM on phrases and beats it on sentences with 0 labels; LoRA with 10% of the labels beats the LSTM with all of them. Held-out: LoRA 0.937, 1.5B k = 4 0.950, LSTM 0.859. Cost: ~180× slower inference (Qwen-0.5B on GPU vs the LSTM on CPU).
- **Robustness**: LLMs hold up on IMDb (P2 −9 points) and the adapted/larger ones on typos in opinion words; no decided difference on Yelp, paraphrases or random typos; the 0-shot model is brittle to the instruction wording (up to −10 points), LoRA is not.
- **Selective prediction** (extra mile): deferring the least confident items (a CV threshold set for 10%; 7–17% on the test sets) lifts LoRA to 0.94–0.97 on every test set; its confidence detects errors better than P2's everywhere.
"""

TEXT["1b"] = r"""
Accuracies in section 1 are sentence-level on the seed-0 folds (6,885 sentences).
- **Letters fail, and the swap shows why.** With (A) negative (B) positive the model answers *B* for every sentence (free generation: "B" 6,885 times); with the options swapped it still answers *B*, now meaning *negative* (99.4%). The letter it picks does not depend on what the letter stands for: a strong letter/position bias. Accuracy is 0.52 / 0.48, the share of the class that *B* happens to stand for.
- **In one order a signal survives, in the other it does not.** The margin between the two letters has AUC 0.93 with swapped letters but 0.47 (chance) in the original order; with a threshold fitted on the other folds the swapped version reaches 0.87. We do not know why the order matters this much; for a 0.5B model letters are a fragile interface.
- **Label words work: 0.902** without any training (AUC 0.96), +38 points over letters (bootstrap over sentences: 95% interval +36.5 to +39.4).
- **Scoring = greedy generation.** Free generation with parsing gives exactly the same predictions on all 6,885 sentences and no invalid answers. Scoring the label tokens is the same decision, needs one forward pass instead of a generation loop, and gives a probability per label (used in sections 1e and 5). We use it from here on.
"""

TEXT["1c"] = r"""
These prompts are deterministic, so the bootstrap over sentences is the appropriate test; the fold-level test is shown too and is more conservative.
- **An underspecified instruction costs a lot, mostly through bias.** `minimal` ("Sentiment: negative or positive?") drops to 0.70: it calls 78% of the sentences negative. Its margin still separates the classes well (AUC 0.92), and with a threshold fitted on the other folds it reaches 0.86. So the model still ranks the sentences sensibly, but its decision is shifted towards *negative*. (`minimal` drops several things at once: the movie-review context, the "bot" framing and "just respond with the option", so we cannot say which one causes the shift.)
- **Among reasonable instructions, wording matters little.** `persona` ties with `base` (+0.2 points; bootstrap P(tie within ±1 point) = 1.00; fold-level P(tie) = 0.947, undecided). *bad/good* instead of *negative/positive*: −0.6 points, a tie at item level (0.99), undecided at fold level. The longer `detailed` instruction, which explains negation and contrast, is 1.5 points worse (item level: P(worse by > 1 point) = 0.99; fold level: P = 0.954, borderline). Its AUC practically equals that of `base` (0.963 vs 0.964): the explanation does not help the model separate the classes, it only shifts its answers further towards *negative* (44% vs 46% positive).
- All reasonable instructions under-predict *positive* (44–47% of predictions vs 52% gold). A threshold fitted on the other folds adds 0.8–2.2 points to each of them (0.912 for `base`): part of the remaining errors is calibration, not understanding.
- We keep `base` (freeze rule: no instruction beats it by more than the ROPE).
"""

TEXT["1d"] = r"""
- **Which demonstrations are drawn matters as much as how many.** With k = 1 the three draws span 3.3 points (0.863–0.896) and within a fold they differ by 5.3 points on average; with k = 4 the draws span 1.3 points, with k = 8 0.6 (but within a fold they still differ by 2.3 points on average).
- **For the 0.5B model we find no evidence that demonstrations help.** No few-shot variant is decided against 0-shot (fold-level test, which includes the draw variance). The mean over the three draws is below 0-shot for k = 1, 2 and 4 (−2.6, −2.1, −0.7 points) and level with it for k = 8 (+0.4). Demonstrations shift the bias further towards *negative* (42–46% positive predictions vs 46% for 0-shot). The new demonstration draws of section 3 confirm this (−0.6 points, undecided). By contrast, the 1.5B model does profit from demonstrations (section 1f): in our two Qwen sizes, in-context learning only helps the larger one.
- **Order** (the same k = 4 draw with all negative demonstrations first, or all positive first): −1.3 and −1.1 points, undecided. Both orders shift the predictions the same way (44% positive vs 45% shuffled), so this is not a simple recency effect; the AUC is unchanged (0.97 for all three).
- k = 8 doubles the prompt length of k = 4 (460 s vs 258 s here). Freeze rule: we keep k = 4 as the few-shot system of section 3 (no k beats 0-shot by more than the ROPE).
"""

TEXT["1e"] = r"""
- **Accuracy falls with temperature**: 0.902 (greedy) → 0.898 (T 0.3) → 0.885 (T 0.7) → 0.861 (T 1.0) → 0.811 (T 1.5); at T 1.5, 2% of the answers are no longer a label. Greedy and T 0.3 differ by 0.35 points (within the ROPE); from T 0.7 on the loss is clear.
- **Why: the model's own uncertainty.** Sampling picks the less probable label with its probability. For 23% of the sentences the greedy answer has p < 0.9, so sampling flips many answers, and more correct ones (the majority) than wrong ones. The accuracy predicted from the label probabilities of the scoring run matches the measurement (0.885 vs 0.885 at T 0.7, 0.864 vs 0.861 at T 1.0); at T 1.5 the measured value is 1 point lower, because some answers are no longer label words.
- **top-p 0.9** removes the unlikely tail (the other label when it has < 10%, and non-label tokens): it recovers 61% of the loss at T 1.0 (0.886) and 20% at T 1.5 (0.830).
- The sampling seed changes accuracy by ≤ 0.3 points (sd), so these differences are not noise.
- For a classification decision there is no reason to sample: we want the most probable label. Sampling would only be useful to estimate uncertainty (e.g. agreement over several samples).
"""

TEXT["1f"] = r"""
- **SmolLM2-360M (another family, similar size) is not a usable 0-shot classifier with this prompt**: it answers *negative* for 98.6% of the sentences (free generation: "negative" 6,686 times, "positive" 113), accuracy 0.49. Its answers are label words, and its margin still ranks the sentences well (AUC 0.92; 0.85 with a threshold fitted on the other folds): the failure is a strong bias, not format or ignorance. Demonstrations remove the bias (53% positive) and raise accuracy to 0.72 (P = 0.96, borderline), with the same ranking quality (AUC 0.92 per fold); 0.72 is still below what the re-thresholded 0-shot model reaches (0.85).
- **Qwen2.5-1.5B** is 2.1 points better than 0.5B 0-shot (bootstrap 95% interval +1.5 to +2.7) and, unlike the 0.5B model, profits from demonstrations: +2.7 points with k = 4 (P = 0.98), reaching **0.949**, with balanced predictions (51% positive) and the best ranking (AUC 0.99).
- Cost: 3× the parameters and 3.7× slower to score 0-shot here (139 s vs 38 s for 6.9k sentences); k = 4 multiplies the prompt length (767 s).
- So a similar-size model of another family can be much worse with the same prompt. With one other model we cannot say whether this is due to its instruction tuning, its pretraining data or its chat template.
"""

TEXT["2b"] = r"""
Noise yardstick: the default configuration with three initialisations / data orders on the same data spans 0.9349–0.9359 (0.1 points). The dev estimate itself has a standard error of ≥ 0.3 points (iid; more, since dev phrases cluster in sentences), but runs on the *same* dev split are paired, so between-run differences of ~0.5 points are probably real, yet all stay below the 1-point ROPE of our freeze rule.
- **Rank matters little.** r = 4, 8 and 32 lie within 0.1 points (0.935–0.936); only r = 1 (135k trainable parameters, 0.03% of the model) is 0.5 points lower. One fold and one run per rank, so this is indicative: the sentiment adaptation needs only a small change of the model.
- **More modules help a little.** Adding the MLP projections gives +0.2 points at r 8 and +0.5 at r 32 (vs attention-only at the same rank), for 4× the trainable parameters, +50% time and +4–5 GB. Below the ROPE: by our freeze rule we keep attention only.
- **Learning rate.** 2e-4 is best in this budget; 5e-5 ends 0.6 points lower, 1e-3 0.9 points lower and dips furthest early (0.88 dev accuracy at step 300; most runs dip there, the default to 0.92).
- **Batch size sets the memory**, not the accuracy: 8 → 4.6 GB, 32 → 11.1 GB, 64 → 19.5 GB (activations scale with the batch), at the same number of examples and within 0.3 points. Batch 8 is 40% slower per example (the GPU is used less efficiently).
- **Data.** Training on full sentences only (4 epochs of 4.9k sentences) reaches 0.928 vs 0.935 with all phrases at the same number of steps, consistent with P2, where the phrase labels helped. (The dev split is scored on phrases too, which may favour the phrase-trained model.)
- **Epochs.** A 2-epoch schedule on fold 0 reaches 0.9415 vs 0.9370 for one epoch (+0.45 points, paired on the same dev split; below the ROPE) at twice the cost. In the second epoch the training loss falls from 0.16 to 0.11 while the dev NLL stays at ~0.17: the model fits the training data further without getting better on dev. (The final 1-epoch runs mostly pick their last checkpoint, but with a learning rate decaying to 0 that is expected.) One epoch is a reasonable trade-off.
- **Full fine-tuning** (all 494M parameters, fp32, lr 2e-5, same 600 steps) reaches 0.937, +0.2 points over LoRA. It needs 27.5 GB and 481 s, against 11.1 GB and 183 s for LoRA on a bf16 base, and 16.9 GB and 360 s for LoRA on an fp32 base (the comparison at equal precision: −10.6 GB and −25% time). The saving is the optimiser state and the gradients of the frozen weights, as sketched in 2a. At 0.5B parameters full fine-tuning still fits on our 64 GB machine; the saving matters for larger models (optimiser state grows with the parameters, the adapter does not) and on a typical 16–24 GB GPU.
- **Choice (freeze rule): r = 8, q/k/v/o, lr 2e-4, batch 32, 1 epoch** (1.08M trainable parameters, ~11 GB, ~7 min per adapter). No alternative beats it by more than the ROPE. The search used one fold and one seed with its own complete short schedule; it ranks configurations, it does not predict the final accuracy.
"""

TEXT["3a"] = r"""
**Primary comparisons** (all decided with P ≥ 0.999 unless stated):
- **LoRA vs P2 LSTM: LoRA better by +6.7 points on phrases (0.936 vs 0.869) and +10.1 on sentences (0.940 vs 0.839).**
- **Qwen-0.5B 0-shot vs P2 LSTM: a tie on phrases (−0.4 points, P(tie) = 0.97), 0-shot better by +6.3 points on sentences (0.902 vs 0.839)**, without any labelled example. Section 3b shows where the difference between the levels comes from.
- **LoRA vs 0-shot: +7.0 points on phrases, +3.9 on sentences.**

Exploratory: on sentences, k = 4 vs 0-shot on 0.5B is undecided (−0.6 points); Qwen-1.5B is better than 0.5B 0-shot (+2.1) and profits from demonstrations (+2.8, P = 0.999). **Qwen-1.5B k = 4 (0.951) vs 0.5B + LoRA (0.940): undecided**, leaning towards 1.5B (difference +1.0 points; P(1.5B better by > 1 point) = 0.51, P(tie) = 0.49). Both phrase-level LLM systems beat P1's MLP + TF-IDF (+5.5 points for 0-shot, +12.5 for LoRA; the other LLM systems were not scored on phrases).

Variance: the 0-shot models are deterministic, so their seed sd is 0 and their fold sd is pure data variance (0.5–0.8 points). LoRA's seed sd is small (0.1 points) and its fold sd is the lowest of all systems on phrases (0.3).

Caveat: SST-2 is part of the GLUE benchmark and freely available, so it may be in Qwen's pre- or instruction-tuning data (not public). The 0-shot result may therefore overstate what the model can do on genuinely new text; our robustness sets (section 4) partly address this.
"""

TEXT["3b"] = r"""
- **What separates the systems is fragment vs full sentence more than length.** The 0-shot model is at 0.862 on fragments vs 0.873 for the P2 LSTM, but at 0.902 vs 0.839 on full sentences. Within each length bin it is weaker than the LSTM on short fragments (1–4 words: −3 to −6 points) and close to it on long fragments (9+ words: +1.5 points), but clearly better on full sentences (9–16 words: +5.0, 17+: +7.5). Fragments are 90% of all SST phrases; their labels describe a part of a sentence out of context, which a 0-shot model must guess and the trained systems learnt from the annotations.
- **LoRA gains over 0-shot on everything**: 6.6–9 points on fragments of every length and 1–4 points on full sentences of 3+ words. It is the best system in every bin (except a tie in the tiny 2-word sentence bin), +2.4 to +11.7 points over the LSTM, with the smallest gains on short fragments and the largest on long phrases. Its accuracy is nearly flat over length (0.93–0.97).
"""

TEXT["3c"] = r"""
- **With 10% of the labels (~4.7k phrases per fold), LoRA reaches 0.923 on phrases and 0.927 on sentences: +10.8 / +16.1 points over the P2 LSTM trained on the same 10%** (0.815 / 0.766), +5.4 / +8.8 over the P2 LSTM trained on *all* labels, and +5.7 / +2.5 over the 0-shot model (all decided, seed 0).
- LoRA@100% vs LoRA@10%: +1.3 points on both levels, undecided, leaning towards 100% being better by more than the ROPE (P = 0.94 on phrases, 0.88 on sentences). Once the model is pretrained, ten times more labels add only about a point.
- So the pretrained LLM is far more label-efficient: no labels give the level of P2 trained on all ~49k (sentence level: better), and 10% of the labels give more than P2 with all of them.
"""

TEXT["3d"] = r"""
- **Inference: Qwen-0.5B is ~180× slower than the P2 LSTM and needs a GPU.** On the same 872 held-out sentences: P2 LSTM ~30k sentences/s on the CPU (pool ~104k/s), Qwen-0.5B ~165/s on the GPU in fp32, with 4 demonstrations ~31/s (5× longer prompts), Qwen-1.5B ~47/s, and with 4 demonstrations ~8.5/s. (We score in fp32 for reproducibility; bf16 was ~3× faster on this GPU, so these LLM numbers are pessimistic.)
- **Few-shot pays for its demonstrations at every query**, LoRA pays once: an adapter takes ~7 min to train and then costs about the same per query as 0-shot (150 vs 165 sentences/s; merging B·A into W would remove the difference).
- **Parameters**: P2's trained parts have 18k (pool) and 169k (LSTM) parameters on top of a frozen fastText table (300 dimensions per word); the LoRA adapter has 1.08M parameters on top of 494M frozen ones.
- **Labelled data**: 0 (0-shot), 8 (k = 4), ~4.7k (LoRA@10%), ~49k (LoRA, P2).
- Trade-off: the 0-shot model gives P2-level or better accuracy without labels, at a large inference cost. If labels exist and many queries are expected, LoRA gives the best accuracy per query cost; few-shot with the 1.5B model is about as accurate (undecided vs LoRA) but the most expensive per query (~18× slower than LoRA on 0.5B).
"""

TEXT["3e"] = r"""
The held-out set confirms the CV picture: every LLM system is better than the P2 LSTM (95% intervals exclude 0): 0-shot 0.906 (+4.7), LoRA 0.937 (+7.9), Qwen-1.5B k = 4 0.950 (+9.1). Directly between LLM systems: LoRA beats 0-shot (+3.1, interval +1.4 to +4.9); 1.5B vs 0.5B 0-shot (+1.4), k = 4 vs 0-shot (−0.8) and 1.5B k = 4 vs LoRA (+1.2) are not resolved on 872 sentences (intervals include 0). The few-shot systems vary with the demonstrations (0.886–0.913 for 0.5B, 0.939–0.960 for 1.5B), LoRA hardly with the seed (0.936–0.938). (The intervals resample the 3 runs of a system, so they describe its average over seeds/draws; a single draw of few-shot varies more.)
"""

TEXT["4a"] = r"""
- **IMDb: the clearest difference.** P2 drops 8–9 points (LSTM 0.859 → 0.771); the LLMs hardly move (−1.2 to +1.5). The difference in drops vs the P2 LSTM is +7.5 to +8.4 points, with 95% intervals well above 0. Part of P2's drop is a bias: on IMDb the P2 LSTM predicts *positive* for only 41% of the reviews (pool: 26%), while gold is 50%; the LLMs stay balanced (45–52%).
- **Length and register are not separated by our data.** All systems lose accuracy with review length, P2 the most (LSTM 0.819 on reviews ≤ 128 tokens, 0.736 on the cut ones; LLMs −4 to −5.5 points). But even the shortest bin (n = 151) is ~5× longer than an SST sentence, so we cannot say how much of P2's drop is the user-review register and how much is length.
- **Yelp (other domain, short)**: P2 LSTM −1.9, P2 pool +2.4, LLMs −0.2 to +2.9. Differences vs the LSTM are +1.7 to +3.3 points, undecided (intervals include 0). Short restaurant reviews are apparently not far from short movie reviews for any system: sentiment words are shared across these domains.
- **Telling the LLM the domain**: a neutral instruction ("a review" instead of "a sentence from a movie review") changes 0-shot accuracy by +0.5 to +1.2 points. The instruction's domain is not the bottleneck.
- Caveats: (1) IMDb, Yelp and SST are standard benchmarks, likely seen in the LLMs' pre- or instruction-tuning data, so "out of distribution" holds for P2 but maybe not for Qwen. (2) The Yelp-polarity labels come from star ratings (the dataset card's definition of which stars count as positive is ambiguous), so mixed reviews add label noise for every system. (3) Long IMDb reviews keep their first and last 128 tokens; 35% are cut. (4) All texts are in SST format (lowercased, tokenised), fair to P2 but unnatural input for an LLM, which may understate the LLMs.
"""

TEXT["4b"] = r"""
- **Back-translation changes more and is noisier**: 79% of the original word types are kept on average, only 39 of 872 sentences are unchanged, and of 50 judged changed pairs (`para_check.csv`) 34 keep meaning and sentiment, 12 drift in meaning but keep the sentiment (e.g. "seinfeld" → "his field") and 4 weaken it (e.g. "schlock" → "lock"). **Qwen's paraphrases are closer to the original**: 247 of 872 are unchanged (28%), and of 50 judged changed pairs 42 are fine, 4 drift, 2 weaken and 2 change the sentiment ("startlingly unfunny comedy" → "surprisingly funny comedy").
- **Back-translation lowers every system by 1.6–3.4 points**, the LLMs slightly more than P2, but no difference in drops is decided (intervals include 0). We cannot explain the drop by label noise: only 4 of 50 judged pairs weakened the sentiment, and noise would not hit the LLMs harder. More likely, the awkward machine-translated wording is itself a shift for every system.
- **Consistency**: the share of unchanged predictions on changed items is higher for the LLMs (back-translation 92–95% vs 90% for P2), but this is partly because they are more accurate (fewer wrong items to flip). Conditioned on the original prediction, a correct answer flips with 4–6% for the LLMs vs 7% for P2 under back-translation, and 2–3% vs 5–8% under Qwen's paraphrases; wrong answers flip far more often for every system (11–31%).
- The Qwen paraphrases come from the same family as our Qwen classifiers, so the LLMs' higher stability there may partly reflect shared wording preferences; the back-translation set has no such confound and shows a smaller version of the same ordering.
- Overall: the LLMs keep correct answers somewhat more often under paraphrase, but they are not more accurate on paraphrased input relative to their own held-out level.
"""

TEXT["4c"] = r"""
- **Hypothesis**: P2 should suffer from typos (a misspelled word is `<unk>` or a different word), the LLMs less (byte-level BPE splits it into known pieces).
- **Random typos (10% / 20% of eligible words) do not separate the systems.** At 20%, P2 LSTM loses 3.1 points, Qwen-0.5B 0-shot 4.8, LoRA 2.6, Qwen-1.5B k = 4 1.6; all differences in drops vs the LSTM are undecided (−1.7 to +1.5 points). One reason the test is weak: random typos rarely hit the few words that carry the sentiment. Another: fastText knows many misspellings, so P2 is less handicapped than expected: at 20% typos 10.2% of the tokens are altered, but only 7.4% become `<unk>` for the LSTM.
- **Targeted typos in every opinion word are a much harder test, and here the adapted or larger LLMs hold up better**: P2 LSTM loses 9.0 points, Qwen-0.5B 0-shot 7.9 (difference in drops +1.1, undecided), but LoRA only 4.4 (+4.5 vs the LSTM, interval +1.9 to +7.1) and Qwen-1.5B k = 4 only 3.9 (+5.1, +2.4 to +7.6).
- So "LLMs are robust to typos" holds only for the adapted or larger models, and only shows when the typos hit the words that matter. Why exactly (e.g. whether these models map the misspelled subword pieces back to the opinion word) we did not test.
"""

TEXT["4d"] = r"""
- **The 0-shot model is brittle to the instruction wording**: two paraphrases of `base` with the same content give 0.870 and 0.805 on held-out (vs 0.906), and the second one changes 20% of the predictions. As in section 1c the decision shifts (paraphrase 1 predicts 40% positive, paraphrase 2 66%; base: 46%) while the ranking hardly changes (AUC in the table): most of the loss is threshold shift.
- **LoRA is not**: with the same paraphrases the fine-tuned model scores 0.932 / 0.933 (vs 0.937) and keeps 96–98% of its predictions, although it was trained with the exact `base` wording. Its drop is smaller than the 0-shot model's by 3.0 and 9.6 points (intervals +1.3 to +4.9 and +6.8 to +12.4).
- **LoRA's decision no longer depends on what the instruction says.** With an *inverted* instruction ("respond with the WRONG option", otherwise the same words as `base`) it keeps 97% of its predictions (0.932). With a generic system prompt ("You are a helpful assistant.") it drops to 0.76: it depends on the prompt *looking like* the training prompt, not on its meaning. The 0-shot model does not follow the inverted instruction either (it answers *negative* to everything, 0.49), so we cannot say LoRA *lost* an ability the 0-shot model had; we can say the instruction no longer steers it.
- So fine-tuning moved the task from the instruction into the weights: robust to rewording, but insensitive to what the instruction asks. For a fixed classification task that is what we want.
"""

TEXT["4sum"] = r"""
| | evidence | strength |
|---|---|---|
| **Label efficiency** | 0-shot ties P2 on phrases and beats it on sentences with 0 labels (caveat: SST-2 may be in Qwen's training data); LoRA with 10% of the labels beats P2 with all of them (3a, 3c) | decided |
| **IMDb (longer user reviews)** | P2 −8 to −9 points, LLMs within ±1.5; drop difference +7.5 to +8.4 (4a) | decided |
| **Targeted typos** | LoRA and 1.5B k = 4 lose 4–5 points less than P2 (4c) | decided for those two |
| **Better confidence** | the LLMs' confidence detects their errors better, also under shift (5) | decided for LoRA on every set; for 0-shot on IMDb, Yelp, targeted typos |
| Domain shift (Yelp), paraphrases, random typos | no decided difference | — |
| **Instruction wording** | 0-shot is *less* robust: a reworded instruction costs up to 10 points; LoRA is robust but ignores the instruction (4d) | a weakness of prompting |
"""

TEXT["5"] = r"""
**Results.** The threshold is chosen on the CV predictions (90% of the CV sentences answered; for LoRA from the 15 fold adapters, applied to the 3 final adapters) and used unchanged on the test sets:
- **Error detection (the fair comparison of the confidence itself)**: LoRA's confidence separates its correct from its wrong answers better than P2's on every set (error-detection AUROC +0.07 to +0.16, all intervals above 0). For the 0-shot model the advantage is decided on IMDb (+0.11), Yelp (+0.08) and the targeted typos (+0.05), not on held-out, paraphrases or random typos. The risk-coverage curves show the same: the area under the error-rate curve (AURC) on held-out is 0.013 (LoRA), 0.027 (0-shot), 0.052 (P2 LSTM); on IMDb P2's rises to 0.125 while the LLMs' stay at 0.013 / 0.028.
- **Coverage** stays at 0.87–0.95 on most sets; on the targeted typos it falls to 0.84 for every system: fewer confident answers is itself a signal of shift.
- **Accuracy on the answered items** (this mixes base accuracy with the ranking): LoRA 0.94–0.97 on every set (held-out 0.937 → 0.972 when 10% are deferred), 0-shot 0.87–0.94, P2 LSTM 0.80–0.89.
- **Calibration**: LoRA is the best calibrated on every set (ECE 0.02–0.04, Brier 0.05–0.08). The 0-shot model has a lower ECE than P2 on most sets, but not under 20% or opinion-word typos (0.059 vs 0.048; 0.074 vs 0.064); its Brier score is lower than P2's on every set. P2's calibration is worst on IMDb (ECE 0.107).
- **Evidence for ideas 2 and 3**: a threshold fitted on other data adds 1–2 points (section 1c), and when three wordings of the 0-shot instruction agree (647 of 872 held-out sentences) the 0-shot model is right 95.5% of the time, vs 76.4% on the 225 where they disagree: disagreement flags hard items.

**Why selective prediction is feasible and should be effective.** Feasible: it needs no new data or training, only the label probabilities we already compute and a threshold fitted on data we already have (CV or dev). Effective because, as measured, errors concentrate on the low-confidence items and this ranking holds up under shift. Limits: (1) at a fixed threshold the error rate on the answered items still rises under shift (LoRA 0.972 → 0.940 on targeted typos); (2) confidence cannot catch errors the model is sure about; (3) someone has to handle the deferred items.
"""

TEXT["6"] = r"""
- **Compute.** All runs of this project took ~9 hours on one laptop GPU (Apple M5 Max), of which ~5 hours for LoRA (the search, 18 + 5 adapters and their scoring) and most of the rest for fp32 scoring. At inference Qwen-0.5B is ~180× slower than the P2 LSTM (LLM on the GPU in fp32, LSTM on the CPU) and needs a GPU; at scale that is a real energy and cost difference, and it grows with model size (1.5B: ~3.5× slower than 0.5B on held-out).
- **What we get for it** (summary in 4e): a usable classifier without labelled data (if SST-2 was not in its training data), much better label efficiency, robustness on longer user reviews (IMDb) and to targeted typos (adapted/larger models), and better confidence estimates. What we do not get: robustness to random typos, domain or paraphrase shift beyond what P2 already has, and (for 0-shot) robustness to the instruction wording.
- **Broader impact.** (1) The pretrained models are trained on large web corpora whose content and licensing are not disclosed; their outputs can reflect biases in that data, and possible test-set contamination makes benchmark numbers hard to trust. (2) Large-scale instruction tuning and preference data rely on human annotation work that is often poorly paid. (3) Training and serving LLMs costs far more energy than a P2-style classifier; for a narrow task like sentiment, a small fine-tuned model (or LoRA on a small LLM) is the proportionate choice. (4) A 0-shot model's decisions can change with an innocuous rewording of the prompt; a deployed system should fix and test its prompt, or fine-tune, and expose its confidence.
"""
