# BugGuardian

BugGuardian is an intelligent software engineering tool for detecting whether a GitHub issue report is performance-bug-related. It follows the Lab 1 bug report classification setting and extends the baseline with confidence-aware prediction and lightweight explanation.

## What the repository contains

- **baseline:** TF-IDF + Gaussian Naive Bayes  
- **proposed model:** TF-IDF + class-balanced Logistic Regression  
- **confidence-aware routing:** every report receives a label and confidence score, with lower-confidence cases recommended for `MANUAL_REVIEW`  
- **lightweight explanations:** linear feature contributions highlight likely trigger terms  
- **evaluation scripts:** repeated within-project testing, cross-project testing, confidence-threshold analysis, and a class-weight ablation  

## Repository layout

```text
bugguardian/
├── config.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── README.md
├── docs/
├── models/saved/
├── results/
├── scripts/
├── src/bugguardian/
├── tests/
├── requirements.txt
├── requirements.pdf
├── manual.pdf
└── replication.pdf
```

## Dataset

Expected Lab 1 files under `data/raw/`:

- `tensorflow.csv`  
- `pytorch.csv`  
- `keras.csv`  
- `incubator-mxnet.csv`  
- `caffe.csv`  

Each CSV contains issue metadata including `Title`, `Body`, and the binary `class` label.

The combined dataset used by the project contains 3,712 issue reports, of which 607 are labelled as performance-related. Result files use the internal project key `incubator-mxnet`; in the report text this repository is referred to as **MXNet**.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH = "src"
```

## Main commands

Generate the dataset summary:

```bash
python scripts/make_dataset_summary.py
```

Run the full experiment suite:

```bash
python scripts/run_all.py
```

Or run the main steps separately:

```bash
python scripts/run_within_comparison.py
python scripts/run_cross_project.py
python scripts/run_confidence_eval.py
python scripts/run_ablation.py
python scripts/train_final_model.py
python scripts/make_figures.py
```

Predict on a new issue report:

```bash
python -m bugguardian.cli predict --title "Training becomes extremely slow on GPU" --body "After upgrading, each epoch is 3x slower and GPU utilisation drops." --model-path models/saved/final_lr_pipeline.joblib --threshold 0.70
```

## Saved outputs

The scripts write raw CSV/JSON artefacts under `results/`, for example:

- `results/data_summary.csv`  
- `results/within_project_comparison.csv`  
- `results/within_project_comparison_summary.csv`  
- `results/within_project_stats.csv`  
- `results/cross_project_results.csv`  
- `results/confidence_thresholds.csv`  
- `results/confidence_thresholds_summary.csv`  
- `results/ablation_class_weight.csv`  
- `results/ablation_class_weight_summary.csv`  
- `results/example_explanations.json`  
- `results/final_model_metadata.json`  
- `results/figures/*.png`  

## Evaluation design

- **Within-project evaluation:** repeated stratified 70/30 splits for each project over 30 seeds (`0` to `29`)  
- **Paired comparison:** baseline and proposed model are evaluated on the same split for each seed  
- **Cross-project protocol:** leave-one-project-out across TensorFlow, PyTorch, Keras, MXNet, and Caffe  
- **Summary metric:** macro F1 (`f1` in the result files)  
- **Additional minority-class metrics:** positive-class precision, recall, F1, predicted positive rate, and average precision  
- **Confidence score:** maximum predicted class probability  
- **Routing rule:** predictions below the selected threshold are marked `MANUAL_REVIEW`  
- **Explanation method:** top active linear-weight contributions from the Logistic Regression model  

## Implementation notes

- The baseline implementation is **Gaussian Naive Bayes**  
- The proposed model uses Logistic Regression with `class_weight='balanced'`  
- The final CLI model is saved as `models/saved/final_lr_pipeline.joblib`  
- `within_project_stats.csv` stores Wilcoxon signed-rank results computed on macro F1  
