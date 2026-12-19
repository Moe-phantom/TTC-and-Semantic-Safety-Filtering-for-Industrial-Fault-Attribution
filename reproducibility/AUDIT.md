# Reproducibility audit

Date: 2026-12-19. Scope: notebooks 2–5, `cache/`, `data/`, README claims.

**Summary.** The deterministic pipeline (features, baselines, 150-sample draw)
reproduces exactly. The repository as committed cannot run end to end, and the
LLM headline result cannot be checked from committed artifacts. The decision
rules given to the LLM were calibrated on the Track B test set. Executed
directly in Python, those rules score 96.7% on the 150-sample set, above every
LLM result reported.

## 1. What reproduces

`reproducibility/repro.py` executes notebook 2's feature code verbatim and
rebuilds Track A, Track B, the three baselines and the 150-sample subsample.

| | Notebook output | Rerun |
|---|---|---|
| SVM / RF / KNN, Track B (712) | 60.25 / 67.13 / 65.45% | 60.25 / 67.13 / 65.45% |
| SVM IR→OR misroutes | 210 | 210 |
| RF on 150-sample set | 67.3% (IR 14, OR 98, Ball 90) | identical |
| SVM on 150-sample set | 58.0% (IR 14, OR 100, Ball 86) | 58.0% (IR 14, OR 100, Ball 60) |

The notebook/README SVM row is internally inconsistent: recalls of 14/100/86
on 50 samples per class give 66.7%, not 58.0%. The rerun's 14/100/60 gives
exactly 58.0%, so the reported Ball recall for SVM (86%) appears to be wrong.

The rebuilt 150 samples match `cache/ttc_cache_qwen3.pkl` on all 150 true
labels, all 150 RF priors, and every kurtosis value quoted in the chains.

Environment used: Python 3, numpy 2.5.3, scipy 1.18.1, scikit-learn 1.10.0.

## 2. Gaps that block reproduction from the repo

1. **Wrong training files in `data/cwru_007/`.** README §3 specifies 105, 118,
   130 (0 HP). The folder contains 106/119/131 (1 HP) and 107/120/132, which
   README §7 itself identifies as the load-confounded set. 105/118/130 are not
   committed. For the rerun they were taken from the mirror notebook 2
   downloads from (`github.com/XiongMeijing/CWRU-1`, `Data/12k_DE/`):
   `IR007_0.mat`→105, `B007_0.mat`→118, `OR007@6_0.mat`→130. The mirror's
   `IR021_0`, `B021_0`, `OR021@6_0` are byte-identical to the committed
   209/222/234.
2. **Missing artifacts.** README §8 lists `cache/ttc_cache_v6.pkl`,
   `cache/df_test_v6.pkl`, `cache/baseline_results_nb2.pkl`, `src/*.py`,
   `paper/main.tex`; none are committed (`src/` holds only `.gitkeep`).
   Without the Llama cache the 84.7% figure cannot be checked.
   `cache/cwru_features.pkl` is from an older pipeline (different bands, 200
   rows) and is not used by the reported results.
3. **Notebooks do not run top to bottom.** Hard-coded Colab/Drive paths
   (`/content/baseline_results (3).pkl`, `os.rename('/content/Untitled
   Folder', ...)`); notebook 3 execution counts are out of order and several
   cells never ran; notebook 3 cell 10 restores a `v5_2` cache and prompt from
   Drive. Notebook file names differ from README §8.
4. **No pinned environment.** No requirements/lock file; README gives only
   lower bounds.
5. **LLM run is not repeatable.** Cerebras `llama3.1-8b`, temperature 0.5, no
   seed, hosted model version not recorded. The "±1%" claim in README §9 has
   no supporting repeated run.
6. **TTRL/DPO.** Neither notebook 4 variant contains saved output for the DPO
   stage or the 73.3% endpoint. Saved SFT runs show 70→80% (lr 2e-4, 5 epochs)
   and 50→70% (lr 1e-4, 4 epochs). README is internally inconsistent: 37/class
   (111 records) vs 47/47/47 oversampling; confidence ≥0.5 vs ≥0.55.

## 3. Validity: rules calibrated on the test set

Notebook 2 cell 31 computes per-class medians on `df_test_B` (0.021 inch, the
evaluation set) and prints "paste into v6_prompt.py". The v6.1 system prompt
(notebook 3 cell 18) hard-codes those medians and ranges as "CLASS PROFILES
(empirical medians at 0.021" severity)" and the thresholds RMS 0.25,
kurtosis 9/10, BPFI/BPFO 1.0.

The four rules, executed in Python (`rules()` in `repro.py`):

| | Accuracy | IR / OR / Ball recall |
|---|---|---|
| Rules, 150-sample set | **96.7%** | 100 / 96 / 94 |
| Rules, all 712 | 98.3% | 99.2 / 99.2 / 96.6 |
| Llama-3.1-8B TTC, N=5 (reported) | 84.7% | 84 / 70 / 100 |
| Qwen3-32B TTC, 3 chains (notebook 5) | 96.7% | 96 / 94 / 100 |
| Rules, 0.007-inch training faults | 66.7% | 100 / **0** / 100 |

Per-class medians, 0.007 → 0.021 inch:

| Class | RMS | Kurtosis |
|---|---|---|
| Inner Race | 0.291 → 0.522 | 2.30 → 4.08 |
| Outer Race | 0.668 → 0.578 | 4.59 → 16.10 |
| Ball | 0.138 → 0.120 | −0.10 → 0.60 |

Consequences:

- Kurtosis is not severity-invariant: Outer Race median kurtosis rises
  ~3.5×. The rule set fails completely on Outer Race at the training severity.
- The +17.4 pp gain over Random Forest compares a classifier that saw only
  0.007-inch data against a rule set fitted to the 0.021-inch test data. The
  gain cannot be attributed to test-time compute.
- The LLM underperforms the rule it is instructed to apply by 12 pp.
  Qwen3-32B's majority vote equals the rule output on 140/150 samples.
- Notebook 5's drafted paper text labels the Qwen row "N=5" (cache has 3
  hypotheses per sample), says "same inference endpoint" (Groq, not Cerebras),
  and claims "the same redistribution direction" (OR recall 94% vs 70%).
- Notebook 3 prints macro-F1 0.634 for N=5 (4 labels, including the empty
  Normal class); README reports 0.845 (3 labels). Same predictions, different
  averaging, not stated.

## 4. Safety shield

- τ=0.45 was selected from a sweep evaluated on the same 30 adversarial cases
  used to report 93.3% recall; there is no held-out adversarial set.
- At τ=0.45 the shield flags 4/10 (40%) of the safe controls.
- The 0.4% false-positive rate is measured on TTC reasoning chains, which
  describe features and rules and contain no maintenance recommendations, so
  they are a weak negative set.
- Notebook 3's own final summary reports τ=0.40 with 3.6% FP-real, not the
  README's τ=0.45.

## 5. Suggested fixes

1. Commit 105/118/130 (or a download script with checksums) and drop or label
   the 1 HP files.
2. Commit `ttc_cache_v6.pkl`, `df_test_v6.pkl`, and the exact system prompt
   used for the cached run.
3. Calibrate rule thresholds on 0.007-inch data or a separate 0.014-inch
   split, never on the evaluation set; report the Python rule baseline next to
   TTC.
4. Hold out adversarial cases for shield threshold selection; evaluate FP on
   real maintenance recommendations.
5. Pin the environment; record model/provider version and run TTC with
   repeated seeds or multiple runs to support any variance claim.
6. Commit the DPO run output or remove the 73.3% figure.

## Running the check

```bash
pip install numpy scipy pandas scikit-learn matplotlib
mkdir -p /tmp/cwru && cp data/cwru_007/97.mat data/cwru_021/{209,222,234}.mat /tmp/cwru/
# add 105.mat, 118.mat, 130.mat from the mirror (see §2.1)
python reproducibility/repro.py notebooks/notebook2_cross_severity_v5_FIXED.ipynb /tmp/cwru /tmp/repro_out.pkl
```
