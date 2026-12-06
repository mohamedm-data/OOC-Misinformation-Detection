<div align="center">

# Detecting Out-of-Context Image-Caption Misinformation with CLIP

**A real photo can still lie.** This project flags news photos that have been paired with a caption from a different story.

[![Live demo](https://img.shields.io/badge/demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://ooc-misinfo-detector.streamlit.app)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[**Live demo**](https://ooc-misinfo-detector.streamlit.app) ·
[**Final report**](DATA5500_FinalReport_Mohamed.pdf) ·
[**Poster**](docs/reports/DATA5500_Poster_Mohamed.pdf) ·
[**Final presentation**](docs/reports/DATA5500_FinalPresentation_Mohamed.pdf) ·
[**All results**](outputs/metrics/results.json)

DATA5500 Senior Design Capstone, Fall 2026 · **Mohamed Mohamed** · Advisor: **Dr. Weijie Pang**

</div>

---

## Table of contents

- [Abstract](#abstract)
- [Overview](#overview)
- [Key results](#key-results)
- [Live demo](#live-demo)
- [How it works](#how-it-works)
- [Data](#data)
- [Getting started](#getting-started)
- [Repository structure](#repository-structure)
- [Detailed results](#detailed-results)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [Project documents](#project-documents)
- [Acknowledgements](#acknowledgements)
- [References](#references)
- [License](#license)

## Abstract

Out-of-context (OOC) misinformation pairs a real, unedited news photo with a caption taken from a different story. Because no pixel is changed, image forensics finds nothing wrong, and text-only fact-checking never looks at the photo. This project builds, evaluates and deploys a system that reads the photo and the caption together and returns a mismatch score. Using the NewsCLIPpings benchmark with frozen CLIP ViT-B/32 embeddings, models were developed in stages: a cosine-similarity baseline, logistic regression, a multilayer perceptron, nonlinear classical models, and finally a swap-aware LightGBM classifier whose 15 extra features measure how unusual a pair's similarity is compared with reference banks of training photos and captions. On a fixed held-out test set of 2,400 pairs, the final model reaches a ROC-AUC of **0.819** (95% CI 0.803 to 0.833), up from 0.716 for raw CLIP similarity, and it lifts the adversarial CLIP-matched swaps from below chance (0.458) to **0.725**. The result is stable across five seeds (0.818 ± 0.002) and grouped cross-validation (0.806 ± 0.003). The model is deployed as **Caption Check**, a public Streamlit app that presents the score as a triage signal for a human fact-checker, not a verdict.

## Overview

Out-of-context (OOC) misinformation pairs a **real, unedited photo** with a caption that misrepresents it. Pixel forensics and reverse image search find nothing wrong, because the image itself is authentic. This project instead asks whether the photo and the caption **mean the same thing**.

The approach uses frozen [CLIP](https://github.com/openai/CLIP) ViT-B/32 embeddings of the image and the caption, builds pair features from them, and trains classifiers on the [NewsCLIPpings](https://github.com/g-luo/news_clippings) benchmark. Models were added one stage at a time, from a cosine-similarity baseline to a **swap-aware LightGBM**. The swap-aware model also scores how unusual a pair's similarity is compared with a reference bank of other news photos and captions. The output is a **mismatch score that supports a human decision; it is not a verdict**.

Every result is reported **per mismatch type**. NewsCLIPpings builds its fake pairs in four different ways, and one of them is designed to fool CLIP itself, so a single aggregate number hides very different behaviour.

<p align="center">
  <img src="picture/fig_progression.png" alt="Test ROC-AUC at each modelling stage, overall and on the adversarial CLIP text-image swaps" width="820">
</p>

## Key results

Final model: **swap-aware LightGBM** (2,049 CLIP pair features + 15 swap-aware features). All numbers are on the same held-out test set of 2,400 pairs (600 per mismatch type), with 95% bootstrap confidence intervals over 1,000 resamples.

| | Result |
|---|---|
| **Test ROC-AUC, all types** | **0.819** [0.803, 0.833] |
| **Test ROC-AUC, adversarial CLIP swaps** | **0.725** [0.684, 0.764], up from 0.458 for the cosine baseline |
| Accuracy / F1 | 0.730 / 0.741 |
| Stability over 5 seeds | 0.818 ± 0.002 (swaps 0.730 ± 0.003) |
| Grouped 5-fold cross-validation | 0.806 ± 0.003 (swaps 0.687 ± 0.005) |
| Train-vs-validation gap | 0.089, the smallest of all models (MLP 0.142, plain LightGBM 0.204) |

**Progression across modelling stages (test ROC-AUC)**

| Stage | Model | All types | CLIP text-image swaps |
|---|---|---|---|
| 1 | Cosine-similarity baseline | 0.716 | 0.458 |
| 2 | Logistic regression, 19.2k training pairs | 0.751 | 0.567 |
| 3 | MLP, 19.2k training pairs | 0.757 | 0.589 |
| 4 | Logistic regression, full 71k training split | 0.763 | 0.567 |
| 5 | MLP, full 71k training split | 0.791 | 0.653 |
| 6 | **Swap-aware LightGBM (final)** | **0.819** | **0.725** |

**Per mismatch type (final model)**

| Mismatch type | How the fake pair was built | ROC-AUC [95% CI] |
|---|---|---|
| Person, SBERT text-text | caption about a similar person | 0.775 [0.739, 0.812] |
| Scene, ResNet place | photo of a similar-looking place | 0.809 [0.774, 0.841] |
| Semantic, CLIP text-image | photo that **CLIP itself** rates as a match | 0.725 [0.684, 0.764] |
| Semantic, CLIP text-text | caption with similar wording | 0.930 [0.912, 0.949] |

**Compared with published work.** On the full official test split (7,264 pairs), the stage 5 MLP reaches **0.714 accuracy**, above the original NewsCLIPpings CLIP ViT-B/32 classifier (0.602) and above human annotators (0.656). See [docs/literature_comparison.md](docs/literature_comparison.md).

## Live demo

**[ooc-misinfo-detector.streamlit.app](https://ooc-misinfo-detector.streamlit.app)**

Upload a photo (or take one with a phone camera), type the caption that ran with it, and press **Analyze**. The app returns:

- a **mismatch score** from 0 to 1 (the probability that the caption is out of context) and a verdict,
- a side-by-side view of what **CLIP similarity alone** would say and what **this model** says,
- the signals behind the score, in plain English,
- a ranked comparison when up to three captions are entered for the same photo.

Verdict thresholds were fixed on validation genuine pairs: a score of **0.65** or more is flagged for checking (about 10% false alarms), and **0.73** or more is a strong flag (about 5%). App code, tests and local run instructions are in [`app/`](app/README.md).

## How it works

```mermaid
flowchart LR
    A[News photo] --> C[CLIP ViT-B/32<br/>image encoder]
    B[Caption] --> D[CLIP ViT-B/32<br/>text encoder]
    C --> E["Pair features (2,049-d)<br/>img, txt, img×txt, |img−txt|, cosine"]
    D --> E
    C --> F["Swap-aware features (15)<br/>rank, CSLS, hubness, neighbours,<br/>contrastive adapter"]
    D --> F
    R[(Reference bank<br/>training-split embeddings)] --> F
    E --> G[LightGBM]
    F --> G
    G --> H[Mismatch score 0–1<br/>+ operating thresholds]
```

1. **Embed.** The photo and caption are encoded with frozen CLIP ViT-B/32 (512-d each, L2-normalised). No fine-tuning.
2. **Pair features.** `[img, txt, img*txt, |img-txt|, cosine]` gives 2,049 features that describe how the two embeddings relate.
3. **Swap-aware features.** Raw cosine similarity fails on the adversarial swaps, because those fake pairs were chosen for high CLIP similarity. So the model also asks *how unusual* the similarity is. For each pair it checks how the caption ranks among about 18,000 training captions for this photo, and how the photo ranks among 25,000 training photos for this caption, and it adds CSLS, hubness and neighbour-similarity scores and a small contrastive adapter. These features are **cross-fitted** on two halves of the training data that share no image or caption, so no pair is ever scored against itself.
4. **Classify.** LightGBM combines both feature sets. It was chosen for **stability** across seeds and folds and for the smallest train-vs-validation gap, not for the single best test AUC.
5. **Operate.** Thresholds for 5% and 10% false alarms are fixed on validation genuine pairs and used by the app.

**Evaluation protocol.** ROC-AUC, accuracy and F1 (threshold chosen on validation), overall and per mismatch type; 95% percentile bootstrap CIs (1,000 resamples, fixed seed); paired bootstrap tests for model differences on identical resampled rows; 5-seed and grouped 5-fold stability checks; calibration (ECE) and error analysis. Nothing is tuned on the test set. Seed 5500 throughout.

## Data

| Dataset | Use |
|---|---|
| **[NewsCLIPpings](https://github.com/g-luo/news_clippings)** (Luo et al., EMNLP 2021) | Annotations and precomputed CLIP ViT-B/32 embeddings (about 2.6 GB) from the Hugging Face *model* repo `g-luo/news-clippings`. Every subset is exactly 50/50 genuine vs. falsified. |
| **Curated subset** | 24,000 pairs from `merged_balanced` (19,200 train / 2,400 val / 2,400 test), balanced across every mismatch type × label cell, no caption overlap between splits. The 2,400-pair test set is used for every model. |
| **Full training split** | All 71,072 `merged_balanced` training pairs and the 7,024-pair validation split (from stage 4 on). |
| **[VisualNews](https://www.cs.rice.edu/~vo9/visualnews/)** (Liu et al., EMNLP 2021) | Source images. Only the first 1.5 GiB of the 91 GB archive is streamed (HTTP range request), to check that the app can recompute the training embeddings. |

The full data is **not** committed. The scripts download it into `data/`. The [`data/`](data/README.md) folder holds the source links, the layout the code expects, and a 104-pair sample in the same file formats.

## Getting started

### Install

```bash
git clone https://github.com/mohamedm-data/OOC-Misinformation-Detection.git
cd OOC-Misinformation-Detection
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested on Apple Silicon (PyTorch MPS) and on Linux CPU.

### Run the demo app locally

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

The CLIP weights (about 600 MB) download on first start. Tests run offline with a stub encoder: `pip install pytest && python -m pytest app/tests -q`.

### Reproduce the results

```bash
./codes/01_download_newsclippings.sh        # NewsCLIPpings annotations + CLIP embeddings (~2.6 GB)
python codes/02_prep_data.py                 # curated 24k subset -> data/curated/
python codes/03_baseline_similarity.py       # cosine baseline, PCA / t-SNE figures
python codes/05_logistic_regression.py       # logistic regression (~25 s)
python codes/07_mlp.py                       # MLP on the subset (~40 s, CPU)
python codes/08_full_split.py                # full 71k split, learning curve, calibration (~6 min, CPU)
python codes/09_nonlinear_and_swaps.py       # nonlinear models + swap-aware features (~62 min, 4 cores)
python codes/10_stability_roc.py             # seeds, grouped CV, ROC curves, operating points (~68 min)
python codes/11_final_model.py               # final model lock (seconds, committed outputs only)
```

<details>
<summary>Optional: embedding reproduction experiments (steps 4 and 6)</summary>

```bash
pip install ftfy "git+https://github.com/openai/CLIP.git"   # step 6 only
mkdir -p data/visualnews_partial
curl -r 0-1610612735 -o data/visualnews_partial/origin_head.tar https://www.cs.rice.edu/~vo9/visualnews/origin.tar
python -I codes/04_own_embeddings.py data/visualnews_partial/origin_head.tar
python codes/06_embedding_preprocessing.py   # ~3.5 min
```
</details>

Every reported number is written to [`outputs/metrics/results.json`](outputs/metrics/results.json). Run times and library versions are in [docs/RUNLOG.md](docs/RUNLOG.md).

## Repository structure

```
.
├── README.md                          this file: abstract, results, structure, setup
├── DATA5500_FinalReport_Mohamed.docx  final report (Word)
├── DATA5500_FinalReport_Mohamed.pdf   final report (PDF)
├── codes/                             all code for the research pipeline, run in order
│   ├── 01_download_newsclippings.sh   download NewsCLIPpings annotations and CLIP embeddings
│   ├── 02_prep_data.py                validate data, build the curated 24k subset
│   ├── 03_baseline_similarity.py      cosine baseline, bootstrap CIs, PCA / t-SNE
│   ├── 04_own_embeddings.py           own CLIP embeddings from a partial VisualNews archive
│   ├── 05_logistic_regression.py      logistic regression + paired comparison with the baseline
│   ├── 06_embedding_preprocessing.py  preprocessing / device / precision variants
│   ├── 07_mlp.py                      MLP on the curated subset
│   ├── 08_full_split.py               full training split, learning curve, calibration, error analysis
│   ├── 09_nonlinear_and_swaps.py      Random Forest, SVM, LightGBM, swap-aware features and models
│   ├── 10_stability_roc.py            5 seeds, grouped 5-fold CV, ROC curves, operating points
│   ├── 11_final_model.py              final model lock and progression figure
│   └── common.py                      shared loading, features, evaluation and plotting
├── data/                              source links, expected layout and a 104-pair sample (see data/README.md)
├── picture/                           all visualizations (charts made by the code; report figures in picture/report/)
├── app/                               Streamlit demo app (see app/README.md)
│   ├── streamlit_app.py               page layout and inputs
│   ├── ooc_model.py                   CLIP encoder, features and Detector used at inference
│   ├── ui/                            result cards and styling
│   ├── assets/                        reference banks and recorded test scores
│   └── tests/                         offline test suite and screenshot script
├── outputs/
│   ├── metrics/                       results.json (every reported number), data_summary.json
│   └── models/                        trained models; final: lgbm_swapaware.txt, swap_adapters.pt, swap_feature_banks.npz
├── docs/
│   ├── reports/                       proposal, plan, design documents, progress reports, poster, final slides
│   ├── literature_comparison.md       results vs. published NewsCLIPpings work
│   ├── RUNLOG.md                      commands, run times, library versions
│   └── BLOCKERS.md                    blockers met during the project and how they were solved
├── .streamlit/config.toml             app theme
├── requirements.txt                   research pipeline dependencies
└── LICENSE
```

## Detailed results

<details>
<summary><b>Stages 1 to 3: baseline, logistic regression and MLP on the 19.2k curated subset</b></summary>

ROC-AUC [95% bootstrap CI] on the 2,400 test pairs:

| Mismatch type | Cosine baseline | Logistic regression | MLP | LR minus baseline (paired) |
|---|---|---|---|---|
| **All types** | 0.716 [0.696, 0.733] | 0.751 [0.733, 0.769] | **0.757** [0.738, 0.774] | **+0.036** [+0.023, +0.050] |
| Person, SBERT text-text | 0.705 [0.663, 0.743] | 0.706 [0.667, 0.746] | 0.706 [0.665, 0.745] | +0.001 [-0.025, +0.027] |
| Scene, ResNet place | 0.744 [0.704, 0.784] | 0.765 [0.728, 0.802] | 0.753 [0.713, 0.791] | +0.021 [-0.006, +0.046] |
| Semantic, CLIP text-image | 0.458 [0.413, 0.506] | 0.567 [0.521, 0.613] | 0.589 [0.543, 0.634] | +0.109 [+0.069, +0.148] |
| Semantic, CLIP text-text | 0.910 [0.886, 0.932] | 0.919 [0.896, 0.940] | 0.920 [0.898, 0.940] | +0.009 [-0.009, +0.028] |

Accuracy / F1 (threshold chosen on validation):

| Mismatch type | Baseline | Logistic regression | MLP |
|---|---|---|---|
| All types | 0.637 / 0.580 | 0.682 / 0.685 | 0.676 / 0.689 |
| Person, SBERT text-text | 0.627 / 0.527 | 0.652 / 0.642 | 0.638 / 0.629 |
| Scene, ResNet place | 0.668 / 0.664 | 0.677 / 0.686 | 0.660 / 0.675 |
| Semantic, CLIP text-image | 0.422 / 0.227 | 0.557 / 0.555 | 0.575 / 0.619 |
| Semantic, CLIP text-text | 0.830 / 0.819 | 0.842 / 0.848 | 0.830 / 0.836 |

- Learned features beat raw similarity overall (the paired CI excludes zero), and almost all of the gain comes from the adversarial CLIP text-image subset.
- MLP minus logistic regression: +0.005 [-0.004, +0.015], not significant. Logistic regression reaches only about 0.80 AUC even on its training data, while the MLP reaches 0.99 train AUC but peaks on validation at epoch 2: the limit is the signal in global CLIP features, not model capacity.
- Baseline threshold 0.2811 (cosine); logistic regression best C = 0.0003; MLP 2049 → 512 → 128 → 1, dropout 0.3.

<p align="center">
  <img src="picture/fig_auc_models_by_method.png" alt="Test ROC-AUC per mismatch type" width="48%">
  <img src="picture/fig_roc_models_by_method.png" alt="ROC curves per mismatch type" width="48%">
</p>
</details>

<details>
<summary><b>Stages 4 and 5: full 71k training split</b></summary>

| Mismatch type | LogReg, 19.2k | LogReg, full 71k | **MLP, full 71k** | MLP minus full LogReg (paired) |
|---|---|---|---|---|
| **All types** | 0.751 | 0.763 [0.745, 0.780] | **0.791** [0.772, 0.808] | **+0.028** [+0.017, +0.040] |
| Person, SBERT text-text | 0.706 | 0.719 [0.678, 0.758] | 0.749 [0.711, 0.785] | +0.031 [+0.006, +0.054] |
| Scene, ResNet place | 0.765 | 0.783 [0.746, 0.819] | 0.787 [0.745, 0.822] | +0.004 [-0.018, +0.025] |
| Semantic, CLIP text-image | 0.567 | 0.567 [0.520, 0.612] | 0.653 [0.607, 0.695] | +0.086 [+0.050, +0.120] |
| Semantic, CLIP text-text | 0.919 | 0.923 [0.899, 0.943] | 0.926 [0.907, 0.945] | +0.003 [-0.009, +0.016] |

- MLP vs. cosine baseline: +0.075 [+0.058, +0.093]. Accuracy 0.708, F1 0.703. On the full official test split (7,264 pairs): 0.794 [0.784, 0.804].
- **Learning curve** (logistic regression): 0.741 / 0.751 / 0.758 / 0.763 at 7.1k / 19.2k / 35.5k / 71.1k pairs. The linear model levels off; the MLP gains most from more data.
- Selected MLP: 2049 → 256 → 1, dropout 0.5, input dropout 0.2, weight decay 0.05 (validation AUC 0.788, best epoch 12).
- **Calibration:** expected calibration error 0.022 (MLP) and 0.023 (logistic regression).
- **Error analysis:** 87 of 2,400 test pairs (3.6%) are confident mistakes (P > 0.8 and wrong). The most confident missed fakes name a specific person or place that fits the kind of scene shown.

<p align="center">
  <img src="picture/fig_learning_curve.png" alt="Learning curve" width="48%">
  <img src="picture/fig_calibration.png" alt="Calibration" width="48%">
</p>
</details>

<details>
<summary><b>Stage 6: nonlinear models, swap-aware features and stability</b></summary>

| Model | All types | CLIP text-image swaps |
|---|---|---|
| Random Forest | 0.741 | 0.541 |
| RBF SVM (15k subsample) | 0.749 | 0.591 |
| LightGBM | 0.781 | 0.631 |
| MLP, full split | 0.791 | 0.653 |
| Logistic regression + swap features | 0.787 | 0.612 |
| MLP + swap features | 0.812 | 0.688 |
| **LightGBM + swap features (final)** | **0.819** [0.803, 0.833] | **0.725** [0.684, 0.764] |
| Ensemble MLP + LightGBM (one run) | 0.825 | 0.718 |

- Nonlinear classical models on the same 2,049 features do not beat the MLP, so its gain is not only from being nonlinear.
- The ensemble scores 0.006 higher in one run but needs two models; swap-aware LightGBM was locked because it is the most stable.

**Operating points** (thresholds fixed on validation genuine pairs, used by the app):

| False alarms (target) | Threshold | Fakes caught [95% CI] | False alarms on test | Precision | Swaps caught |
|---|---|---|---|---|---|
| 5% | 0.732 | 38.3% [35.8, 41.0] | 4.4% | 89.7% | 20.0% |
| 10% | 0.650 | 52.0% [49.0, 54.7] | 10.0% | 83.9% | 39.0% |

<p align="center">
  <img src="picture/fig_roc_all_models.png" alt="ROC curves for all models" width="48%">
  <img src="picture/fig_stability.png" alt="Stability over seeds and folds" width="48%">
</p>
</details>

<details>
<summary><b>Why the CLIP text-image swaps are the hardest case</b></summary>

This subset pairs captions with images that **CLIP itself** rated as similar. A CLIP-similarity threshold therefore scores *below chance* there (AUC 0.458): falsified pairs have a slightly *higher* mean cosine than genuine ones (0.300 vs. 0.295). Trained classifiers recover part of the gap, and the swap-aware features lift it to 0.725, above the 0.7 level the instructor set as sufficient for this subset.
</details>

<details>
<summary><b>Can the app recompute the training embeddings?</b></summary>

Own CLIP ViT-B/32 embeddings (`openai/clip-vit-base-patch32`, Hugging Face Transformers) for 2,641 VisualNews images and their captions, compared with the provided embeddings:

| Check | Result |
|---|---|
| Caption embeddings, cosine | mean 0.999999 |
| Image embeddings, cosine | mean 0.9936, median 0.9971, min 0.901 |
| Image-caption similarity, own vs. provided | Pearson r = 0.993 |

Ten preprocessing variants (HF vs. OpenAI package, fp32 vs. fp16, CPU vs. MPS, resizing methods, EXIF handling) all land at a mean of 0.9935 to 0.9937 and differ from each other by at most 0.0005. The remaining gap tracks image size instead (0.986 for images under 300 px on the short side, 0.998 at 600 px and above), which points to different image bytes behind the provided embeddings, not a different pipeline. The default HF `CLIPProcessor` is as faithful as any alternative, so the app uses it.

<p align="center">
  <img src="picture/fig_embedding_variants.png" alt="Embedding agreement by preprocessing variant" width="60%">
</p>
</details>

<details>
<summary><b>Embedding-space projections</b></summary>

PCA and t-SNE of 2,000 test pairs show **no** genuine/falsified separation in 2-D (logistic regression on the 2-D coordinates gives AUC 0.46 to 0.51), but they show clear clustering by mismatch type.
</details>

## Limitations and responsible use

- **A signal, not a verdict.** At the 10% false-alarm threshold the model still misses about half of the fakes, and about 1 in 6 of its flags is a genuine pair. A person should check the source before calling anything misinformation.
- **Adversarial swaps stay hardest.** Captions paired with photos that CLIP itself rates as a match reach about 0.73 AUC, the weakest of the four types.
- **Names and places.** Global CLIP features capture the kind of scene, not who is in it, so a caption naming the wrong public figure in a plausible setting is often missed.
- **Domain.** Trained on English-language news photos and captions from four outlets (BBC, The Guardian, USA Today, The Washington Post). Other languages, social-media images, memes and screenshots are out of scope. CLIP reads at most 77 tokens of a caption.
- **No external evidence.** The model sees only the image and the caption. Published methods that retrieve web evidence score higher (about 0.85 to 0.93 accuracy) but answer a different question.

## Project documents

| Document | Link |
|---|---|
| **Final report** | [PDF](DATA5500_FinalReport_Mohamed.pdf), [Word](DATA5500_FinalReport_Mohamed.docx) |
| Final presentation slides | [PDF](docs/reports/DATA5500_FinalPresentation_Mohamed.pdf) |
| Research poster | [PDF](docs/reports/DATA5500_Poster_Mohamed.pdf) |
| Project proposal | [PDF](docs/reports/DATA5500_Proposal_Mohamed.pdf) |
| Project plan | [PDF](docs/reports/DATA5500_ProjectPlan_Mohamed.pdf) |
| Design document | [v1](docs/reports/DATA5500_DesignDocument_Mohamed_v1.pdf), [v2](docs/reports/DATA5500_DesignDocument_Mohamed_v2.pdf) |
| Progress reports | [2](docs/reports/DATA5500_ProgressReport2_Mohamed.pdf), [3](docs/reports/DATA5500_ProgressReport3_Mohamed.pdf), [4](docs/reports/DATA5500_ProgressReport4_Mohamed.pdf), [5](docs/reports/DATA5500_ProgressReport5_Mohamed.pdf), [6](docs/reports/DATA5500_ProgressReport6_Mohamed.pdf) |
| Comparison with published work | [docs/literature_comparison.md](docs/literature_comparison.md) |
| Run log and blocker log | [RUNLOG.md](docs/RUNLOG.md), [BLOCKERS.md](docs/BLOCKERS.md) |

## Acknowledgements

- **Dr. Weijie Pang**, project advisor, for feedback throughout the semester, including the push toward nonlinear baselines, model stability and the adversarial swaps.
- The authors of **NewsCLIPpings** and **VisualNews** for making their datasets openly available.
- **OpenAI** for releasing CLIP, and the **Hugging Face Transformers**, **PyTorch**, **scikit-learn**, **LightGBM** and **Streamlit** projects.

## References

1. Radford et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision.* ICML. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
2. Luo, Darrell and Rohrbach (2021). *NewsCLIPpings: Automatic Generation of Out-of-Context Multimodal Media.* EMNLP. [arXiv:2104.05893](https://arxiv.org/abs/2104.05893)
3. Liu, Wang, Wang and Ordonez (2021). *Visual News: Benchmark and Challenges in News Image Captioning.* EMNLP. [arXiv:2010.03743](https://arxiv.org/abs/2010.03743)
4. Aneja, Bregler and Niessner (2021). *COSMOS: Catching Out-of-Context Misinformation with Self-Supervised Learning.* [arXiv:2101.06278](https://arxiv.org/abs/2101.06278)
5. Papadopoulos et al. (2024). *Similarity over Factuality: Are we making progress on multimodal out-of-context misinformation detection?* [arXiv:2407.13488](https://arxiv.org/abs/2407.13488)
6. Ke et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS.

## License

The code is released under the [MIT License](LICENSE). Data is not redistributed here: NewsCLIPpings and VisualNews keep their own licenses and terms of use, and the images belong to their original news publishers.
