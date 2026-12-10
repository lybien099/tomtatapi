# Publication-Ready English Tables, Figure Captions & Reviewer Response Snippets (`SIMDTE2027_0085`)

All tables, confidence intervals, Holm-adjusted $p$-values, and counts below are generated directly from the finalized 18,000 AI outputs + 500 `human_summary` reference abstracts via [build_paper_metrics.py](file:///c:/Users/Bien/Desktop/BC_NCKH/Fix_bai_bao/12%20prompt%20fix%20evaluate%20temp/build_paper_metrics.py). All 18,000 requests have `status = success` and `finish_reason = stop`.

---

## Table 1 (Replacement/Expansion). Execution Provenance & Thinking/Reasoning Configuration Matrix

| Model | Prompt Block | Execution Date (UTC) | Provider / Endpoint | `max_tokens` | Temperature | Thinking / Reasoning Configuration | Output Tokens Mean (Median) | Logged Reasoning Tokens Mean |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Claude** (`claude-haiku-5-5`) | `Baseline`, `P1_CoD`, `P2_FactCore`, `P3_LostInMiddle` | 2026-11-24 (13 patched 2026-11-28) | `anthropic` (standard) | 16,384 | Omitted | No explicit thinking flag (`P2`/`P3` median output tokens 3,343 / 2,348.5 vs `P1` 357.0) | 607.9–3,270.8 (357–3,343) | Not separated |
| | `S1`, `S2`, `L50`, `L150`, `O1`, `O2` | 2026-11-24 (4 pilot seeded) | `anthropic_batch` | 32,768 | Omitted | `default_adaptive` | 3,675.9–10,097.6 (3,175–9,324.5) | Not separated |
| | `D50`, `D100` | 2026-11-26 | `anthropic_batch` | 32,768 | Omitted | `adaptive` (`effort = low`) | 7,756.9–10,657.7 (6,930.5–9,498) | Not separated |
| **DeepSeek** (`deepseek-v4.1-flash`) | `S1`, `S2`, `L50`, `L150`, `O1`, `O2` | 2026-10-10..11 | `deepseek` (stream) | 4,096 | Unlogged | `reasoning: enabled = false` | 103.0–386.3 (98–370.5) | 0.0 (500/500 = 0) |
| | `Baseline`, `P1_CoD`, `P2_FactCore`, `P3_LostInMiddle` | 2026-11-25 (`Baseline` 149..501 patched 2026-11-27) | `openrouter` (DeepInfra) | 16,384 | 0.0 | `reasoning: enabled = true` | 1,644.0–4,768.0 (1,441–4,125) | 1,039.0–4,507.9 |
| | `D50`, `D100` | 2026-11-27 | `openrouter` (DeepInfra) | 16,384 | 0.0 | `reasoning: effort = low` | 7,071.2–8,194.1 (6,248.5–7,374.5) | 6,775.2–7,874.4 |
| **GPT** (`openai/gpt-6-luna`) | `S1`, `S2`, `L50`, `L150`, `O1`, `O2` | 2026-10-10..11 (`guid` 499 `O1`, 501 `S1` patched) | `openai` (5,429) / `openrouter` (71) | Unlogged / 4,096–16,384 | Unlogged | Built-in reasoning active | 289.0–3,427.0 (283–3,149) | 91.5–3,229.0 |
| | `Baseline`, `P1_CoD`, `P2_FactCore`, `P3_LostInMiddle` | 2026-11-27 (3 glitch retries) | `openrouter` | 16,384 | 0.0 (`guid` 363 `P2` at 0.1) | Built-in reasoning active | 238.0–343.2 (225–260.5) | 35.9–183.3 |
| | `D50`, `D100` | 2026-11-27 | `openrouter` (OpenAI) | 16,384 | 0.0 | `reasoning: effort = low` | 1,031.8–1,050.2 (1,082–1,094.5) | 829.8–831.4 |

---

## Table 2 (Updated & Expanded). Word Count, Strict Mechanical Compliance, Failure Breakdown, and Tolerance Sensitivity ($n = 500$ per cell)

| Model | Prompt | Budget | $W(s)$ Mean (SD) | Strict Pass (%) | Over-Len (%) | Para Fail (%) | Format Fail (%) | $\pm 10$ Words (%) | $\pm 15$ Words (%) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Claude** | `Baseline` | Free | 257.37 (79.43) | 99.8 | 0.0 | 0.0 | 0.2 | 99.8 | 99.8 |
| | `D50` | 95--105 | 105.15 (8.36) | 74.4 | 25.6 | 0.0 | 0.0 | 92.2 | 96.0 |
| | `D100` | 95--105 | 105.90 (7.88) | 68.8 | 31.2 | 0.0 | 0.0 | 91.6 | 95.2 |
| | `S1` | 95--105 | 103.03 (1.91) | 92.0 | 8.0 | 0.0 | 0.0 | 99.8 | 100.0 |
| | `S2` | 95--105 | 103.49 (2.70) | 90.6 | 9.4 | 0.0 | 0.0 | 99.0 | 99.2 |
| | `P1_CoD` | $\leq 100$ | 123.35 (15.18) | 5.6 | 94.4 | 0.0 | 0.0 | 22.0 | 32.6 |
| | `P2_FactCore` | $\leq 100$ | 113.18 (14.15) | 18.0 | 82.0 | 0.4 | 0.0 | 50.4 | 62.2 |
| | `P3_LostInMiddle` | $\leq 100$ | 110.76 (13.50) | 24.8 | 75.2 | 0.0 | 0.0 | 56.2 | 67.2 |
| | `L50` | $\leq 50$ | 49.84 (2.23) | 74.0 | 26.0 | 0.0 | 0.0 | 99.6 | 100.0 |
| | `L150` | $\leq 150$ | 159.90 (17.04) | 32.4 | 67.6 | 0.0 | 0.0 | 58.4 | 68.4 |
| | `O1` | 95--105 | 102.99 (2.17) | 94.4 | 5.6 | 0.0 | 0.0 | 99.4 | 99.6 |
| | `O2` | 95--105 (2p) | 103.69 (6.11) | 88.0 | 11.8 | 0.2 | 0.0 | 97.4 | 97.8 |
| **DeepSeek** | `Baseline` | Free | 295.51 (114.83) | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 100.0 |
| | `D50` | 95--105 | 103.44 (2.21) | 98.0 | 2.0 | 0.0 | 0.0 | 100.0 | 100.0 |
| | `D100` | 95--105 | 103.88 (1.92) | 97.4 | 2.6 | 0.0 | 0.0 | 99.8 | 100.0 |
| | `S1` | 95--105 | 168.13 (35.36) | 0.2 | 99.8 | 0.0 | 0.0 | 1.2 | 3.0 |
| | `S2` | 95--105 | 162.34 (37.75) | 1.2 | 98.2 | 0.0 | 0.0 | 3.6 | 6.4 |
| | `P1_CoD` | $\leq 100$ | 97.72 (3.52) | 97.6 | 2.4 | 0.0 | 0.0 | 100.0 | 100.0 |
| | `P2_FactCore` | $\leq 100$ | 97.55 (3.75) | 97.4 | 2.6 | 0.0 | 0.0 | 100.0 | 100.0 |
| | `P3_LostInMiddle` | $\leq 100$ | 97.96 (3.52) | 96.2 | 3.8 | 0.0 | 0.0 | 99.8 | 99.8 |
| | `L50` | $\leq 50$ | 49.50 (11.80) | 61.8 | 38.2 | 0.0 | 0.0 | 85.8 | 91.2 |
| | `L150` | $\leq 150$ | 191.03 (52.16) | 19.8 | 80.2 | 0.0 | 0.0 | 27.8 | 31.2 |
| | `O1` | 95--105 | 169.10 (38.64) | 0.4 | 99.6 | 0.0 | 0.0 | 1.4 | 3.4 |
| | `O2` | 95--105 (2p) | 189.19 (45.78) | 0.8 | 99.0 | 0.6 | 0.0 | 1.0 | 2.4 |
| **GPT** | `Baseline` | Free | 143.79 (46.38) | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 100.0 |
| | `D50` | 95--105 | 132.15 (16.97) | 4.0 | 96.0 | 0.0 | 0.0 | 10.0 | 15.6 |
| | `D100` | 95--105 | 141.64 (23.04) | 2.2 | 97.8 | 0.0 | 0.0 | 5.6 | 9.2 |
| | `S1` | 95--105 | 105.54 (4.40) | 59.4 | 40.2 | 0.0 | 0.0 | 93.8 | 98.6 |
| | `S2` | 95--105 | 104.98 (4.60) | 71.4 | 28.6 | 0.0 | 0.0 | 94.4 | 97.4 |
| | `P1_CoD` | $\leq 100$ | 109.37 (12.83) | 22.4 | 77.6 | 0.0 | 0.0 | 57.4 | 71.8 |
| | `P2_FactCore` | $\leq 100$ | 101.49 (11.91) | 46.4 | 53.6 | 0.0 | 0.0 | 78.0 | 88.2 |
| | `P3_LostInMiddle` | $\leq 100$ | 103.44 (11.88) | 37.0 | 63.0 | 0.0 | 0.0 | 72.2 | 84.0 |
| | `L50` | $\leq 50$ | 53.34 (6.48) | 46.8 | 53.2 | 0.0 | 0.0 | 85.6 | 94.0 |
| | `L150` | $\leq 150$ | 136.18 (22.72) | 72.4 | 27.6 | 0.0 | 0.0 | 86.6 | 90.0 |
| | `O1` | 95--105 | 105.56 (4.46) | 64.2 | 35.8 | 0.0 | 0.0 | 94.8 | 97.4 |
| | `O2` | 95--105 (2p) | 105.77 (5.91) | 66.4 | 33.6 | 0.0 | 0.0 | 90.2 | 96.2 |

*Note: Under-length failures occur only in `DeepSeek S2` (0.6%), `DeepSeek O2` (0.2%), and `GPT S1` (0.4%). Under $\pm 10\%$ tolerance on `L50` ($\leq 55$ words), pass rates are 97.6% (Claude), 75.4% (DeepSeek), and 71.6% (GPT).*

---

## Table 3 (Dual-Layer Replacement). Direct Prompt-List Entity Retention (`dansachthucthe.json`) and Post-hoc NER Grounding

| Model | Prompt | Direct Ref Retained Exact (%) | Direct Ref Retained Norm (%) | Threshold Pass Exact / Norm ($n$, %) | Strict Mech Pass (%) | Joint Pass Strict Norm ($n$, %) | Joint Pass $\pm 10$ Norm ($n$, %) | Post-hoc NER Density | Post-hoc NER Prec vs Src |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Claude** | `D50` | 77.76 (13.32) | 77.99 (13.23) | 498 (99.6) / 498 (99.6) | 74.4 | 371 (74.2) | 459 (91.8) | 0.1361 | 0.9897 |
| | `D100` | 95.02 (11.02) | 95.15 (10.97) | 343 (68.6) / 349 (69.8) | 68.8 | 251 (50.2) | 325 (65.0) | 0.1782 | 0.9904 |
| **DeepSeek** | `D50` | 83.36 (13.10) | 83.53 (13.05) | 497 (99.4) / 497 (99.4) | 98.0 | 487 (97.4) | 497 (99.4) | 0.1593 | 0.9890 |
| | `D100` | 95.75 (12.59) | 96.00 (12.41) | 381 (76.2) / 391 (78.2) | 97.4 | 380 (76.0) | 391 (78.2) | 0.2022 | 0.9775 |
| **GPT** | `D50` | 85.24 (13.00) | 85.48 (12.84) | 497 (99.4) / 497 (99.4) | 4.0 | 20 (4.0) | 50 (10.0) | 0.1227 | 0.9890 |
| | `D100` | 97.75 (8.52) | 97.81 (8.49) | 406 (81.2) / 409 (81.8) | 2.2 | 10 (2.0) | 26 (5.2) | 0.1427 | 0.9851 |

*Note: `dansachthucthe.json` contains 7,931 reference entity items across 500 documents (mean 15.86, median 14.0, range 2--55), of which 1,757 items (22.15%) across 478/500 documents (95.6%) are substrings nested inside longer items. Under `D100`, adversarial hyphen/underscore word-gluing appears in 5 DeepSeek summaries (`guid` 141, 231, 336, 340, 391) and 4 GPT summaries (`guid` 231, 295, 322, 386).*

---

## Table 4 (v3 Standardized). Paired Within-Model Contrasts (95% Bootstrap CI, 5,000 Resamples, Seed `20261012`, Holm-Adjusted $p$)

| Contrast | Model | $\Delta W$ [95% CI] | $\Delta$ ROUGE-Lsum [95% CI] | $\Delta$ BERTScore-F1 [95% CI] | $\Delta$ Source\_Sem\_Align [95% CI] | $\Delta$ SLOR [95% CI] |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `L150$-$L50` | Claude | $+110.06$ [108.52; 111.60]\*\*\* | $-4.75$ [$-5.56$; $-3.99$]\*\*\* | $-1.27$ [$-1.40$; $-1.14$]\*\*\* | $+0.060$ [0.052; 0.068]\*\*\* | $+0.430$ [0.398; 0.463]\*\*\* |
| | DeepSeek | $+141.53$ [137.02; 146.16]\*\*\* | $-4.75$ [$-5.62$; $-3.88$]\*\*\* | $-1.35$ [$-1.50$; $-1.20$]\*\*\* | $+0.058$ [0.049; 0.066]\*\*\* | $+0.559$ [0.518; 0.600]\*\*\* |
| | GPT | $+82.84$ [80.75; 84.94]\*\*\* | $-2.10$ [$-2.79$; $-1.43$]\*\*\* | $-0.87$ [$-0.99$; $-0.75$]\*\*\* | $+0.044$ [0.038; 0.051]\*\*\* | $+0.480$ [0.449; 0.512]\*\*\* |
| `S2$-$S1` | Claude | $+0.47$ [0.20; 0.77]\*\* | $-0.03$ [$-0.47$; 0.41] | $+0.02$ [$-0.07$; 0.11] | $-0.008$ [$-0.012$; $-0.003$]\*\* | $-0.022$ [$-0.044$; $-0.002$]\* |
| | DeepSeek | $-5.80$ [$-9.03$; $-2.42$]\*\* | $+0.35$ [0.04; 0.68] | $+0.11$ [0.05; 0.17]\*\* | $0.000$ [$-0.005$; 0.005] | $-0.013$ [$-0.033$; 0.007] |
| | GPT | $-0.56$ [$-1.08$; $-0.05$] | $+0.26$ [$-0.10$; 0.62] | $+0.09$ [0.02; 0.16]\* | $+0.007$ [0.003; 0.012]\*\* | $+0.062$ [0.043; 0.083]\*\*\* |
| `O2$-$O1` | Claude | $+0.70$ [0.20; 1.31]\* | $+0.02$ [$-0.46$; 0.47] | $0.00$ [$-0.09$; 0.09] | $-0.003$ [$-0.008$; 0.002] | $+0.085$ [0.064; 0.106]\*\*\* |
| | DeepSeek | $+20.10$ [15.87; 24.28]\*\*\* | $-0.46$ [$-0.80$; $-0.12$]\* | $-0.03$ [$-0.10$; 0.04] | $+0.019$ [0.014; 0.024]\*\*\* | $+0.135$ [0.115; 0.156]\*\*\* |
| | GPT | $+0.20$ [$-0.42$; 0.82] | $-0.59$ [$-0.98$; $-0.22$]\*\* | $-0.14$ [$-0.21$; $-0.06$]\*\* | $+0.004$ [$-0.001$; 0.009] | $+0.056$ [0.035; 0.077]\*\*\* |
| `D100$-$D50` | Claude | $+0.75$ [$-0.28$; 1.76] | $-1.15$ [$-1.65$; $-0.63$]\*\* | $-0.61$ [$-0.72$; $-0.50$]\*\*\* | $-0.021$ [$-0.028$; $-0.014$]\*\*\* | $-0.095$ [$-0.124$; $-0.065$]\*\*\* |
| | DeepSeek | $+0.43$ [0.19; 0.68]\*\* | $-1.86$ [$-2.30$; $-1.45$]\*\*\* | $-0.77$ [$-0.88$; $-0.67$]\*\*\* | $-0.038$ [$-0.045$; $-0.031$]\*\*\* | $-0.158$ [$-0.189$; $-0.127$]\*\*\* |
| | GPT | $+9.49$ [7.59; 11.38]\*\*\* | $-1.01$ [$-1.34$; $-0.67$]\*\*\* | $-0.44$ [$-0.52$; $-0.36$]\*\*\* | $-0.014$ [$-0.019$; $-0.008$]\*\*\* | $-0.066$ [$-0.089$; $-0.042$]\*\*\* |
| `P2$-$P1` | Claude | $-10.16$ [$-11.86$; $-8.50$]\*\*\* | $+1.22$ [0.79; 1.65]\*\*\* | $+0.37$ [0.27; 0.46]\*\*\* | $+0.013$ [0.008; 0.017]\*\*\* | $-0.040$ [$-0.062$; $-0.017$]\*\* |
| | DeepSeek | $-0.16$ [$-0.55$; 0.23] | $+1.43$ [1.02; 1.83]\*\*\* | $+0.46$ [0.37; 0.54]\*\*\* | $+0.021$ [0.015; 0.027]\*\*\* | $+0.220$ [0.193; 0.246]\*\*\* |
| | GPT | $-7.88$ [$-8.96$; $-6.85$]\*\*\* | $+1.45$ [1.02; 1.86]\*\*\* | $+0.47$ [0.39; 0.56]\*\*\* | $+0.014$ [0.008; 0.019]\*\*\* | $+0.083$ [0.061; 0.105]\*\*\* |

*Significance markers (Holm-corrected within family and metric): \* $p_{\text{Holm}} < 0.05$, \*\* $p_{\text{Holm}} < 0.01$, \*\*\* $p_{\text{Holm}} < 0.005$.*

---

## Table 5 (v3 Standardized). Reference-Based & Source-Based Automatic Metrics Across Dataset Abstracts and 12 Prompt Conditions

*(Ranges below summarize min--max of prompt-level means across the 11 constrained prompts; `Baseline` and `human_summary` are listed explicitly.)*

| Metric (Evaluated per `evaluate_v3.py`) | Dataset `human_summary` ($n=500$) | Claude (11 Constrained / `Baseline`) | DeepSeek (11 Constrained / `Baseline`) | GPT (11 Constrained / `Baseline`) |
| :--- | :--- | :--- | :--- | :--- |
| Word count $W(s)$, mean (SD) | 38.66 (11.22) | 49.84--159.90 / 257.37 | 49.50--191.03 / 295.51 | 53.34--141.64 / 143.79 |
| ROUGE-Lsum (vs Abstract, F1) | -- | 19.51--24.25 / 16.18 | 18.22--22.97 / 15.61 | 18.30--21.79 / 19.57 |
| ROUGE-Lsum Precision / Recall | -- | P: 12.23--21.74 / R: 28.88--51.87 | P: 11.23--21.08 / R: 26.84--54.12 | P: 11.88--19.09 / R: 26.91--45.61 |
| BERTScore-F1 (vs Abstract) | -- | 84.39--86.45 / 84.70 | 83.72--86.21 / 84.39 | 84.10--86.04 / 85.21 |
| `Source_Sem_Align` (Full-source Bi-Encoder) | 0.696 (0.125) | 0.722--0.782 / 0.789 | 0.740--0.820 / 0.866 | 0.706--0.753 / 0.737 |
| `Extractive_Density` (Median range) | 2.188 | 2.543--3.706 / 3.587 | 2.412--4.821 / 7.988 | 1.881--3.109 / 2.352 |
| `Novel_2gram_Pct` (Mean range) | 54.03 (21.86) | 41.58--52.53 / 47.45 | 35.43--54.49 / 25.74 | 51.72--64.23 / 59.01 |
| `MATTR-25` (Length-invariant diversity) | 0.957 (0.048) | 0.931--0.945 / 0.941 | 0.915--0.957 / 0.935 | 0.939--0.949 / 0.947 |
| `Entity_Precision_Src` (Post-hoc NER) | 0.946 (0.176) | 0.971--0.990 / 0.979 | 0.953--0.989 / 0.974 | 0.961--0.989 / 0.972 |
| `Corpus_PPL` (`VietAI/gpt-neo-1.3B`) | 8.87 | 6.80--10.88 / 5.79 | 6.71--13.99 / 5.41 | 8.42--14.32 / 7.85 |
| `SLOR` (Median range) | 4.741 | 4.464--4.899 / 5.079 | 4.426--5.079 / 5.254 | 4.287--4.757 / 4.813 |
| Single-Sentence % (`Sentence_Count <= 1`) | 69.6% | 0.0--1.0% / 0.0% | 0.0--39.2% / 0.0% | 0.0--2.2% / 0.0% |

---

## Table 6 (New). Two-Layer Abbreviation Behavior Audit (`09_abbreviation_behavior_audit.csv`, $n = 500$ per cell)

*(Layer 1 preserves `evaluate_v3.py` counts; Layer 2 separates whitespace/punctuation compression variants such as `"TP. HCM"` $\rightarrow$ `"TP.HCM"` from true semantic novel abbreviations such as `BLHS`, `VKS`, `HĐQT`, `SN`, `UBND`, `Q.`, `P.`.)*

| Model | Prompt | $W(s)$ Mean | Total Abbrev / Sum (Mean) | Abbrev / 100w | `v3` Novel Abbrev (%) | Layer 2a: Spacing Variant (%) | Layer 2b: True Semantic Novel (% / Total) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dataset** | `human_summary` | 38.66 | 0.25 | 0.62 | 1.6% | 0.0% | 3.6% (20) |
| **Claude** | `Baseline` | 257.37 | 1.11 | 0.43 | 1.2% | 0.0% | 1.6% (8) |
| | `D50` / `D100` | 105.15 / 105.90 | 1.11 / 1.38 | 1.06 / 1.30 | 0.2% / 0.2% | 0.2% / 0.2% | 0.4% (2) / 0.2% (1) |
| | `O1` / `L50` | 102.99 / 49.84 | 0.69 / 0.43 | 0.67 / 0.87 | 0.4% / 0.4% | 0.4% / 0.4% | 0.0% (0) / 0.0% (0) |
| | `P1_CoD` / `P2` / `P3` | 123.35 / 113.18 / 110.76 | 1.01 / 0.88 / 0.86 | 0.82 / 0.78 / 0.78 | 4.4% / 2.2% / 3.8% | 3.2% / 1.6% / 2.4% | 2.4% (13) / 1.2% (6) / 3.2% (18) |
| **DeepSeek** | `Baseline` | 295.51 | 2.06 | 0.68 | 13.6% | 12.0% | 2.2% (14) |
| | `D50` / `D100` | 103.44 / 103.88 | 1.27 / 1.60 | 1.22 / 1.54 | 0.8% / 3.0% | 0.8% / 2.0% | 0.2% (1) / 1.6% (36) |
| | `O1` / `L50` | 169.10 / 49.50 | 1.06 / 0.37 | 0.63 / 0.75 | 7.0% / 8.6% | 6.4% / 8.4% | 1.2% (9) / 0.4% (3) |
| | `P1_CoD` / `P2` / `P3` | 97.72 / 97.55 / 97.96 | 0.75 / 0.79 / 0.71 | 0.77 / 0.81 / 0.72 | 18.2% / 16.0% / 16.2% | 13.8% / 13.8% / 12.2% | **10.6% (66)** / 5.2% (30) / **11.8% (73)** |
| **GPT** | `Baseline` | 143.79 | 0.60 | 0.40 | 11.0% | 10.6% | 0.6% (3) |
| | `D50` / `D100` | 132.15 / 141.64 | 1.23 / 1.50 | 0.93 / 1.04 | 0.2% / 0.0% | 0.2% / 0.0% | 0.0% (0) / 0.0% (0) |
| | `O1` / `L50` | 105.56 / 53.34 | 0.47 / 0.24 | 0.44 / 0.46 | 6.8% / 4.6% | 6.6% / 4.2% | 0.2% (1) / 0.8% (4) |
| | `P1_CoD` / `P2` / `P3` | 109.37 / 101.49 / 103.44 | 0.59 / 0.62 / 0.47 | 0.54 / 0.62 / 0.46 | 11.6% / 9.4% / 9.4% | 10.2% / 8.4% / 8.2% | 2.2% (12) / 1.2% (7) / 1.4% (8) |

---

## Table 7 (New). `P1_CoD` (Chain of Density) vs `D50`/`D100` Across the 4-Step Density Spectrum and High Entity Load (`10a`, `10b`, `10c`)

| Model | Condition | $W(s)$ Mean (Strict %) | Ref Ent Norm (%) | $\geq 50\%$ Pass (%) | `Entity_Prec` | `Sem_Align` | `SLOR` Mean (All / `>30` Ent, $n=26$) | `Novel_2g` (%) | `Semicolon` | `paren>=3` / Glue |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Claude** | `O1` | 102.99 (94.4) | 45.24 | 41.0 | 0.9771 | 0.7647 | 4.716 / 4.620 | 46.99 | 0.26 | 5 / 0 |
| | `P1_CoD` | 123.35 (5.6) | 62.92 | 76.0 | 0.9771 | 0.7667 | **4.879 / 4.822** | 45.45 | 0.49 | **109** / 0 |
| | `D50` | 105.15 (74.4) | 77.99 | **99.6** | 0.9897 | **0.7806** | 4.755 / 4.379 | 42.82 | **0.19** | 13 / 0 |
| | `D100` | 105.90 (68.8) | 95.15 | 98.4 | **0.9904** | 0.7596 | 4.660 / 4.564 | 42.33 | 0.30 | 58 / 0 |
| **DeepSeek** | `O1` *(no-think)* | 169.10 (0.4) | 66.54 | 79.4 | 0.9765 | 0.8009 | 4.933 / 4.812 | 38.18 | 1.44 | 26 / 0 |
| | `P1_CoD` | 97.72 (97.6) | 54.41 | 59.8 | 0.9530 | 0.7432 | 4.472 / 4.369 | **52.81** | 1.49 | 93 / 0 |
| | `D50` | 103.44 (**98.0**) | 83.53 | **99.4** | **0.9890** | **0.7775** | **4.651** / 4.347 | 41.36 | **0.97** | 32 / 0 |
| | `D100` | 103.88 (97.4) | 96.00 | 98.0 | 0.9775 | 0.7397 | 4.493 / 4.374 | 44.20 | 1.24 | 92 / **5** |
| **GPT** | `O1` | 105.56 (64.2) | 40.43 | 29.8 | 0.9611 | 0.7213 | 4.459 / 4.400 | **60.71** | 1.25 | 0 / 0 |
| | `P1_CoD` | 109.37 (22.4) | 51.80 | 53.6 | 0.9648 | 0.7387 | **4.629** / 4.515 | 57.45 | 1.52 | 27 / 0 |
| | `D50` | 132.15 (4.0) | 85.48 | **99.4** | **0.9890** | **0.7529** | 4.623 / 4.517 | 52.41 | **1.23** | 1 / 0 |
| | `D100` | 141.64 (2.2) | 97.81 | 99.2 | 0.9851 | 0.7391 | 4.557 / 4.601 | 51.72 | 1.71 | 17 / **4** |

*Note: Within-model paired contrasts (`10b_p1_cod_vs_d_paired_contrasts.csv`): `P1_CoD - O1` raises ref-entity retention on Claude (`+17.68 pp`, $p_{\text{Holm}} = 0.001$) and GPT (`+11.37 pp`, $p_{\text{Holm}} = 0.001$). `D50` outperforms `P1_CoD` on ref-entity retention (`+15.08` to `+33.69 pp`), `Entity_Precision_Src`, and `Source_Sem_Align` (all $p_{\text{Holm}} = 0.001$), whereas `P1_CoD` outperforms `D100` on `SLOR` for Claude (`+0.219`) and GPT (`+0.072`, both $p_{\text{Holm}} = 0.001$), `Novel_2gram_Pct` (`+3.12` to `+8.61 pp`), and avoids `D100`'s `>20-30`-entity collapse (`DeepSeek D100` at `21-30` entities: `SLOR = 4.279`; at `>30` entities: `57.69%` `paren>=3` and 5 hyphen-gluing cases; `GPT D100` at `>30` entities: `188.19` words, `4.04` semicolons, 4 underscore-gluing cases).*

---

## Table 8 (New). `P3_LostInMiddle` Positional Coverage Stratified by Source Article Length (`11a`, `11b`)

| Model & Prompt | All Docs (`n=500`) `Mid_exc` (%) | `<=300w` (`n=128`) `Mid_exc` | `501-700w` (`n=108`) `Mid_exc` | `>900w` (`n=36`) `Mid_exc` | Long `>700w` (`n=80`) `Lead` / `Mid_exc` / `Tail` | Long `>700w`: `Mid<20%` (%) | Long `>700w` (`n=67`): Mid-First Ent Ret (%) | Long `>700w`: `SLOR` / Semicolon |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dataset `human`** | 30.93 | 37.57 | 25.99 | 30.07 | 47.09 / 26.22 / 26.70 | 56.25 | 4.01 | 4.840 / 0.29 |
| **Claude `Baseline`** | 30.29 | 31.72 | 29.41 | 28.36 | 37.79 / 28.02 / 34.19 | 16.25 | 52.17 | 5.079 / 0.44 |
| **Claude `P1_CoD`** | 26.82 | 31.68 | 24.33 | 18.26 | 50.19 / 20.41 / 29.40 | 52.50 | **26.78** | 4.848 / 0.55 |
| **Claude `P2_FactCore`** | 27.57 | 31.90 | 25.39 | 22.30 | 46.21 / 23.16 / 30.64 | 45.00 | 23.78 | 4.768 / 0.51 |
| **Claude `P3_LostInMiddle`** | **29.23** | 32.45 | **28.09** | **24.49** | 43.09 / **25.57** / 31.34 | **40.00** | 24.11 | 4.629 / **1.03** |
| **DeepSeek `Baseline`** | 31.64 | 32.38 | 31.58 | 26.74 | 35.34 / 28.37 / 36.28 | 23.75 | 70.35 | 5.223 / 3.99 |
| **DeepSeek `P1_CoD`** | 28.15 | 31.05 | 26.78 | 22.41 | 47.15 / 23.85 / 29.00 | 41.25 | 24.57 | 4.379 / 1.84 |
| **DeepSeek `P2_FactCore`** | 27.24 | 31.00 | 24.76 | 19.38 | 50.52 / 22.46 / 27.02 | 52.50 | 22.02 | 4.617 / 1.54 |
| **DeepSeek `P3_LostInMiddle`** | **31.61** | 32.57 | **32.30** | **25.79** | 41.74 / **28.09** / 30.17 | **35.00** | **25.29** | 4.323 / **2.20** |
| **GPT `Baseline`** | 28.38 | 29.53 | 29.51 | 23.71 | 36.71 / 25.34 / 37.96 | 37.50 | 21.11 | 4.870 / 1.36 |
| **GPT `P1_CoD`** | 28.78 | 30.60 | 29.36 | 24.26 | 41.52 / 25.37 / 33.11 | 37.50 | 19.43 | 4.507 / 1.79 |
| **GPT `P2_FactCore`** | 27.30 | 30.42 | 26.76 | 21.13 | 40.62 / 23.15 / 36.22 | 45.00 | 15.82 | 4.623 / 1.31 |
| **GPT `P3_LostInMiddle`** | **29.86** | 31.57 | **29.83** | **26.15** | 37.69 / **27.87** / 34.45 | **32.50** | **19.60** | 4.425 / **1.81** |

*Note: On long articles (`>700` words, $n=80$), `P3_LostInMiddle - P2_FactCore` significantly increases `Mid_exc` on DeepSeek (`+5.64 pp`, 95% CI `[+2.56; +8.65]`, $p_{\text{Holm}} = 0.002$) and GPT (`+4.72 pp`, `[+2.57; +6.93]`, $p_{\text{Holm}} = 0.001$), and on Claude relative to `P1_CoD` (`+5.15 pp`, `[+2.93; +7.40]`, $p_{\text{Holm}} = 0.002$), while cutting severe middle-drop (`Mid_exc < 20%`) from `45.0–52.5%` to `32.5–40.0%` (DeepSeek McNemar $p_{\text{Holm}} = 0.047$ vs `P2`). However, mitigation is partial: `Mid-first` entity retention gains are non-significant ($p_{\text{Holm}} \geq 0.457$), and `P3` incurs consistent fluency (`SLOR` $-0.139$ to $-0.294$, $p_{\text{Holm}} = 0.001$) and semicolon penalties (`+0.50` to `+0.66`, $p_{\text{Holm}} = 0.001$).*

---

## Publication-Ready Figure Captions (`paper_metrics_output/figures/`)

- **Figure 1 (`fig1_compliance_and_tolerance_3models.png`):** *(a) Strict mechanical compliance across the 11 constrained prompt conditions ($n = 500$ per cell), highlighting the impact of active reasoning on `D50`/`D100` (98.0%/97.4% for DeepSeek; 74.4%/68.8% for Claude) versus non-thinking `S1`/`S2`/`O1`/`O2` (0.2--1.2% for DeepSeek). (b) Length tolerance sensitivity on the 95--105-word conditions comparing strict ($\pm 5$) and relaxed ($\pm 10$ words) thresholds, showing Claude rises to 91.6--99.8% while structural non-adherence persists in non-thinking DeepSeek (1.0--3.6%) and entity-prioritizing GPT (5.6--10.0%).*
- **Figure 2 (`fig2_length_distribution_and_baseline_3models.png`):** *Whitespace word-count distributions (median and interquartile range) across all 12 conditions for Claude, DeepSeek, and GPT relative to the 95--105-word target window and the dataset reference abstract mean (38.66 words).*
- **Figure 3 (`fig3_lexical_semantic_pr_f1_3models.png`):** *Decomposition of reference-based lexical and semantic metrics into Precision (P), Recall (R), and F1 alongside un-truncated source semantic alignment (`Source_Sem_Align`), demonstrating that higher `L50` F1 scores stem from length matching against short (~39-word) abstracts whereas `L150` substantially increases Recall and source alignment.*
- **Figure 4 (`fig4_extractiveness_entity_and_telegraphic_3models.png`):** *(a) Median [IQR] extractive fragment density (resistant to near-verbatim outliers such as DeepSeek `L150` `guid=249` with `ED = 370.0`); (b) novel 2-gram percentage; (c) post-hoc NER entity density; and (d) telegraphic compression via semicolons and novel abbreviations.*
- **Figure 5 (`fig5_fluency_ppl_slor_and_simpson_3models.png`):** *(a) Corpus perplexity and (b) median SLOR evaluated with `VietAI/gpt-neo-1.3B-vietnamese-news`; (c) Simpson's paradox in Spearman correlations between perplexity and word count when pooling 12 prompt budgets versus evaluating within fixed length budgets.*
- **Figure 6 (`fig6_abbreviation_behavior.png`):** *(a) Total abbreviation density per 100 whitespace words across all 12 prompt conditions, showing peaks under `D50`/`D100` (0.93--1.54/100w) driven by verbatim copying of source/list abbreviations; (b) two-layer decomposition of novel abbreviations into whitespace compression variants (e.g., `"TP. HCM"` $\rightarrow$ `"TP.HCM"`, hatched) versus true semantic novel abbreviations (`BLHS`, `VKS`, `HĐQT`, `SN`, `Q.`, `P.`, solid), revealing DeepSeek's 4--8$\times$ higher semantic abbreviation rate under `P1_CoD` (10.6%) and `P3_LostInMiddle` (11.8%).*
- **Figure 7 (`fig7_p1_cod_vs_d_tradeoff.png`):** *Comparison of implicit Chain-of-Density (`P1_CoD`) against explicit entity-list constraints (`D50`, `D100`) and baseline (`O1`): (a) reference-entity retention vs fluency (`SLOR`) across the 4-step density spectrum; (b)--(c) stratification by source entity load (`<=10` to `>30`), showing `D100` fluency collapse and `word_gluing_reward_hack` at `>20-30` entities whereas `P1_CoD` remains fluent; (d) `Source_Sem_Align` and semicolon count across the spectrum.*
- **Figure 8 (`fig8_p3_lost_in_middle_by_length.png`):** *(a)--(c) Middle-third exclusive bigram share (`Mid_exc %`) across five source-length bins (`<=300` to `>900` words) for Claude, DeepSeek, and GPT; (d)--(f) paired comparison on long articles (`>700` words, $n=80$), showing that `P3_LostInMiddle` recovers middle-third content relative to `P2_FactCore` and `P1_CoD` at the cost of higher semicolon compression and lower `SLOR` fluency.*

---

## Ready-to-Use English Reporting Snippets & Reviewer Response Bullets

### Sample Results Snippet 1 (Length-Match Bias & Entity Retention)
> "Evaluating `ROUGE-Lsum` and `BERTScore` against the dataset's reference abstracts (mean 38.66 words) reveals a pronounced length-match bias: `L50` achieves higher `ROUGE-Lsum` F1 (21.79--24.25) and `BERTScore-F1` (86.04--86.45) than `L150` (18.22--19.69 and 84.86--85.18) solely because shorter summaries match the abstract's brevity. Decomposing P/R shows that expanding the budget from `L50` to `L150` raises `ROUGE-Lsum` Recall by +18.70 to +27.28 points and full-source `Source_Sem_Align` by +0.044 to +0.060 ($p_{\text{Holm}} = 0.0014$). Under `D50`/`D100` evaluated directly against the prompt-supplied `reference_entities` list (`dansachthucthe.json`), all three models retain 77.99--85.48% (`D50`) and 95.15--97.81% (`D100`) of entities, but joint compliance with the 95--105-word cap diverges sharply (`D100`: DeepSeek 76.0%, Claude 50.2%, GPT 2.0%). Moreover, 22.15% of reference entity items are nested substrings (478/500 documents), inducing parenthetical entity stuffing and 9 instances of adversarial hyphen/underscore word-gluing under `D100` (e.g., `guid=231`, `336`)."

### Sample Results Snippet 2 (Two-Layer Abbreviation Audit, `P1_CoD` vs `D50/D100`, & `P3_LostInMiddle` on Long News)
> "A two-layer abbreviation audit distinguishes whitespace compression (`"TP. HCM"` $\rightarrow$ `"TP.HCM"`, 955 instances across all three models: 526 DeepSeek, 401 GPT, 28 Claude) from true semantic abbreviation (`BLHS`, `VKS`, `HĐQT`, `SN`, `Q.`, `P.`). While `D50`/`D100` yield the highest total abbreviation density (0.93--1.54 per 100 words) due to copying list forms verbatim, true novel abbreviations surge under `Group P` on DeepSeek (`P1_CoD`: 10.6%, `P3_LostInMiddle`: 11.8% vs 0.0--3.2% on Claude/GPT). Comparing implicit density (`P1_CoD`) against explicit entity lists (`D50`/`D100`) shows that `P1_CoD` boosts reference-entity retention over `O1` on Claude (+17.68 pp) and GPT (+11.37 pp, $p_{\text{Holm}} = 0.001$) without a NER list, yet `D50` remains superior when clean entities are available (+15.08 to +33.69 pp retention, higher `Source_Sem_Align`, fewer semicolons). Above `>20-30` entities, however, `P1_CoD` preserves fluency (`SLOR` 4.515--4.822) and avoids `D100`'s word-gluing artifacts. Finally, stratifying by source length shows that middle-third exclusive coverage drops on longer articles (`>700` words, $n=80$, max 1,434 words): `P3_LostInMiddle` partially mitigates this decline—raising `Mid_exc` over `P2_FactCore` by +5.64 pp on DeepSeek ($p_{\text{Holm}} = 0.002$) and +4.72 pp on GPT ($p_{\text{Holm}} = 0.001$), and over `P1_CoD` on Claude by +5.15 pp ($p_{\text{Holm}} = 0.002$)—but 32.5--40.0% of long articles still exhibit `<20%` middle share, mid-introduced entity retention gains remain non-significant ($p_{\text{Holm}} \geq 0.457$), and `SLOR` drops significantly ($-0.139$ to $-0.294$) alongside elevated semicolon usage. Because VietNews articles reach at most 1,434 words, these findings characterize medium-long news compression under a 100-word bottleneck rather than multi-thousand-token long-context retrieval."

### Point-by-Point Reviewer Response Summary
- **Comment #1 (Placeholders):** Resolved. All `Group P` prompts were re-executed across all three models using clean, placeholder-free templates (`P1_CoD`, `P2_FactCore`, `P3_LostInMiddle`), reducing placeholder/clarification failures to 0/1,500 per model.
- **Comment #2 (Entity evaluation):** Resolved. Table 3 now separates (i) direct instruction compliance scored against the exact prompt-supplied `dansachthucthe.json` lists (both exact and Vietnamese abbreviation-normalized matching, with a quantitative audit of 22.15% nested entries and 9 `D100` word-gluing cases) from (ii) independent post-hoc NER `Entity_Density` and `Entity_Precision_Src`.
- **Comment #3 (Claude compliance & tolerance):** Resolved. We report the updated November re-runs, break failures down into over-length (>99% of errors), under-length, paragraph, and format violations (with upgraded regex removing false positives on news prose), and add $\pm 10 / \pm 15$-word sensitivity analysis showing Claude reaches 91.6--99.8% under $\pm 10$ words on `D50/D100/S1/S2/L50/O1/O2`.
- **Comment #4 (Similarity metrics & Vietnamese segmentation):** Resolved. `evaluate_v3.py` evaluates `ROUGE-1/2/L/Lsum` (P/R/F1) using `VnCoreNLP` Vietnamese word/sentence segmentation and `BERTScore` (P/R/F1) against reference abstracts, replaces truncated `Src_BERTScore` with un-truncated `Source_Sem_Align`, and supplements them with `Extractive_Density` (Median [IQR]), `Novel_2gram_Pct`, and `SLOR`.
- **Comment #5 (Coherence, baseline, provenance):** Partially resolved technically; human evaluation still needed. Single-sentence outputs are no longer assigned `1.0`, `Adjacent_Sent_Sim` is relegated to `diagnostic_archive`, unconstrained `Baseline` outputs ($n=500$) are included for all three models, and full API/thinking provenance is tabulated. Answering RQ3 conclusively on discourse coherence and factual faithfulness still requires adding a small blinded human evaluation (or narrowing RQ3 claims strictly to local cohesion and post-hoc grounding).
- **Comments #6--#9 (Sampling, naming, AI declaration, conciseness):** Addressed in the revised organization guide: unify dataset naming (`VietNews-Abs-Sum (VNDS)`), isolate the AI-assistance statement into a dedicated declaration section, remove repetitive hedging from Results, and consolidate limitations into Section 5.
