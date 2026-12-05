# Customer Churn Prediction

**Team:** Angelos Stavrakoglou ([@Aarion90](https://github.com/Aarion90)) · Dimitrios Arvanitis ([@ArvanitisD](https://github.com/ArvanitisD))

Big Blue Data Academy · AI Engineering bootcamp · GitHub Project 1: Machine Learning & NLP

## Project description

Use historical customer data to predict which customers are likely to leave a service (Finance/Telecom). Binary classification: 1 = the customer left (churn), 0 = stayed (Supervised Learning: Classification).

**Dataset:** [Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) (IBM sample data, also on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)): 7,043 customers, 21 columns, target `Churn` (Yes/No).

## Repository structure

```
customer_churn_prediction/
├── data/                 # Raw and processed data (large files are git-ignored)
│   ├── raw/              # Original, untouched data
│   └── processed/        # Cleaned data produced by src/preprocess.py
├── notebooks/            # Jupyter notebooks for EDA and experimentation
│   ├── 00_github_tools.ipynb   # git helpers: status, pull, push, branches, pull requests
│   └── 01_eda.ipynb            # exploratory data analysis
├── src/                  # Modular Python scripts for the final pipeline
│   ├── preprocess.py     # Text cleaning / feature engineering
│   ├── train.py          # Model training and saving
│   └── evaluate.py       # Metrics and visualization
├── models/               # Saved model files (.pkl, .h5, ...) — git-ignored
├── documentation/        # Flowcharts and model architecture diagrams
├── requirements.txt      # Python libraries
└── README.md
```

## Setup

```bash
git clone https://github.com/Aarion90/customer_churn_prediction.git
cd customer_churn_prediction
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Put the dataset in `data/raw/` (it is not pushed to GitHub).

## How to run the pipeline

```bash
python src/preprocess.py --input data/raw/<file>.csv --text-col text --label-col label
python src/train.py
python src/evaluate.py
```

- `preprocess.py` → `data/processed/processed.csv`
- `train.py` → `models/model.pkl` + `data/processed/test.csv`
- `evaluate.py` → printed metrics, `models/metrics.json`, `documentation/confusion_matrix.png`

## Team workflow

1. `git pull` before you start working.
2. One branch per task: `git checkout -b feature/<task>`.
3. Small, clear commits, then `git push -u origin feature/<task>`.
4. Open a Pull Request to `main`; the other teammate reviews and merges.
5. Never commit large data or model files (see `.gitignore`).

## Results

| Model | Accuracy | F1 (macro) | Notes |
|---|---|---|---|
| TF-IDF + Logistic Regression (baseline) | – | – | |

## Conclusions

_To be completed._
