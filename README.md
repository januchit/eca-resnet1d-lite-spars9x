# ECA-ResNet1D-Lite on SPARS9x — reproducibility repository

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/REPLACE_WITH_GITHUB_USER/eca-resnet1d-lite-spars9x/blob/main/notebooks/ECA_ResNet1D_Lite_SPARS9x.ipynb)

This repository contains the training code and configuration for **ECA-ResNet1D-Lite**, the
model proposed in:

> Mekruksavanich, S.; Jitpattanakul, A. *Lightweight Shoulder Physiotherapy Exercise
> Recognition via Efficient Channel Attention and Depthwise Separable Residual Networks on
> Wrist-Worn IMU.* **Computers** (MDPI), manuscript `computers-4463393`, under revision.

It exists to answer one reviewer request: **let a stranger reproduce the numbers in the
paper.** It ships only the proposed model — no baselines (TCN, DeepConvLSTM, InceptionTime,
Transformer, TinyHAR, TinierHAR) and no attention-ablation variants (SE, CBAM, MHSA) — run
under three cross-validation protocols on the SPARS9x dataset.

> Update the Colab badge URL and the `PROVENANCE`/DOI fields in `CITATION.cff` once this
> repository has a real GitHub location and the article has a final DOI.

## Getting the dataset

SPARS9x belongs to Boyer et al. and is distributed under **IEEE DataPort** terms. It is
**not included in this repository** — download it yourself from IEEE DataPort, then point
the notebook (or `DATA_ROOT` in your own script) at the folder containing the per-subject
CSV files. Nothing in `src/` or `notebooks/` will run without it.

```python
DATA_ROOT = '/path/to/SPARS9x/Raw_Dataset'   # folder of per-subject CSV files
```

## Quick start

Open [`notebooks/ECA_ResNet1D_Lite_SPARS9x.ipynb`](notebooks/ECA_ResNet1D_Lite_SPARS9x.ipynb)
in Colab (badge above), set `Runtime → Change runtime type → GPU`, edit `DATA_ROOT` to point
at your copy of SPARS9x, and **Run All**. No other edit is required. The notebook is
self-contained (it inlines the code from `src/`) and ends with a verification cell that
checks the run against `results/expected_results.json` and prints PASS/FAIL per item.

To run the same code outside Colab:

```bash
pip install -r requirements.txt
python -c "
from src.data import load_dataset
from src.model import build_eca_resnet1d_lite
from src.protocols import protocol_A_window, protocol_B_grouped, protocol_C_loso

X, y, yint, subj, bout = load_dataset(data_root='/path/to/SPARS9x/Raw_Dataset')
results = protocol_C_loso(build_eca_resnet1d_lite, X, y, subj)
"
```

## The three protocols

| Protocol | Split level | Validation source | Note |
|---|---|---|---|
| **A** — window-level stratified 5-fold | window | inner `StratifiedKFold(n_splits=9)` on the training partition | **Biased reference condition.** Overlapping 50 %-stride windows from the same bout can land in both train and test; kept only because the submitted manuscript used this protocol and readers need a like-for-like comparison. |
| **B** — bout-level grouped 5-fold | bout | inner `GroupKFold(n_splits=9)` on the training partition, grouped by bout | Leakage-free in-distribution estimate. |
| **C** — leave-one-subject-out, 20 folds | subject | 3 of the 19 training subjects held out | Leakage-free, subject-independent — the primary evidence for the paper's claims. |

## Validation-set construction

The submitted version of this paper used the **test fold as the validation set**, so
`EarlyStopping(monitor='val_accuracy', restore_best_weights=True)` selected weights using
test-set accuracy. That defect was Reviewer 1's most serious comment, and fixing it is the
whole reason this repository exists.

In every protocol here, the validation set is drawn from the **training partition only** and
is disjoint from the test partition at that protocol's grouping level. Each protocol
function in [`src/protocols.py`](src/protocols.py) — and the equivalent cells in the
notebook — carries an `assert` that enforces this on every fold:

- Protocol B asserts the training and inner-validation bout ids share no bout with the test
  bout ids.
- Protocol C asserts the held-out test subject appears in neither the training nor the
  validation mask.

These assertions are not defensive boilerplate; they are the evidence a reader needs that
the leak is fixed, and they will raise `AssertionError` immediately if a future edit
reintroduces it.

## Expected results

**Data pipeline** (exact — deterministic, no training involved):

| Quantity | Expected |
|---|---|
| Subjects | 20 |
| Windows retained | 5,276 |
| Bouts (activity-only rule) | 239 |
| Per-class window counts | 904, 861, 879, 830, 1022, 780 |
| Trainable / non-trainable / total parameters | 13,036 / 576 / 13,612 |
| Multiply–accumulate operations per window | 459,072 |

**Accuracy** (subject to GPU/cuDNN non-determinism — check within **± 0.3 percentage
points**, do not expect bit-exact reproduction):

| Protocol | Expected |
|---|---|
| A, window 5-fold | 98.84 ± 0.30 % |
| B, grouped 5-fold | 97.36 ± 1.93 % |
| C, LOSO | 97.77 ± 2.33 % |

cuDNN kernel selection is not bit-reproducible across GPU models/driver versions, so
promising exact reproduction of the accuracy figures would be dishonest — the tolerance
above is the right way to read a re-run.

## Repository layout

```
eca-resnet1d-lite-spars9x/
├── README.md
├── LICENSE                      (MIT for the code)
├── requirements.txt             (pinned: tensorflow==2.20.*, scikit-learn, numpy, pandas, scipy, matplotlib)
├── CITATION.cff
├── notebooks/
│   └── ECA_ResNet1D_Lite_SPARS9x.ipynb     <- the main deliverable
├── src/
│   ├── data.py                  (loader, windowing, bout assignment)
│   ├── model.py                 (ECA-ResNet1D-Lite only, + params/MACs counters)
│   ├── protocols.py             (the three CV protocols + the assertions)
│   └── config.py                (all constants in one place)
└── results/
    └── expected_results.json    (the verification targets above)
```

`src/` exists so the configuration is greppable rather than buried in notebook cells —
Reviewer 1 asked specifically for configuration files. The notebook inlines the same code
(rather than importing `src/`) so it runs standalone in Colab without cloning the repo
first; the two are kept in sync by construction and should never diverge.

## Hardware and runtime

The full run is 30 folds (5 + 5 + 20) of a 13.6 K-parameter model on 4-second windows. On a
Colab **L4** GPU this takes on the order of tens of minutes total; expect longer on a T4 and
faster on an A100. Exact wall time depends on how many epochs each fold runs before
`EarlyStopping` triggers (patience 50, max 200 epochs).

## Citation

If you use this code, please cite the paper (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{mekruksavanich2026ecaresnet1dlite,
  title   = {Lightweight Shoulder Physiotherapy Exercise Recognition via Efficient Channel
             Attention and Depthwise Separable Residual Networks on Wrist-Worn IMU},
  author  = {Mekruksavanich, Sakorn and Jitpattanakul, Anuchit},
  journal = {Computers},
  publisher = {MDPI},
  year    = {2026},
  note    = {Manuscript computers-4463393; update with the final volume/issue/DOI once published}
}
```
