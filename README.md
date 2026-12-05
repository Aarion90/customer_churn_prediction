# Customer Churn Prediction

**Team:** Angelos Stavrakoglou ([@Aarion90](https://github.com/Aarion90)) · Dimitrios Arvanitis ([@ArvanitisD](https://github.com/ArvanitisD))

Big Blue Data Academy · AI Engineering bootcamp · GitHub Project 1: Machine Learning & NLP

## Project description

Use historical customer data to predict which customers are likely to leave a service (Finance/Telecom). Binary classification: 1 = the customer left (churn), 0 = stayed (Supervised Learning: Classification).

**Dataset:** [Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) (IBM sample data, also on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)): 7,043 customers, 21 columns, target `Churn` (Yes/No).

## Repository structure

```
customer_churn_prediction/
├── data/
│   ├── raw/                      # telco_customer_churn.csv (IBM Telco Customer Churn dataset)
│   └── processed/
├── notebooks/
│   ├── 01_eda.ipynb              # EDA and preprocessing: correlations, encoding, train/test split, scaling
│   ├── model1.ipynb              # Linear Regression and Random Forest
│   ├── 02_neural_network.ipynb   # PyTorch neural network (training)
│   └── 03_evaluation.ipynb       # evaluation of the 3 models: confusion matrix, classification report, ROC/AUC
├── models/
│   ├── model1.ipynb              # Linear Regression only
│   └── model1_evaluation.ipynb   # evaluation of the Linear Regression
├── documentation/
│   └── pipeline.md               # pipeline flowchart
├── requirements.txt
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

The dataset is included in `data/raw/telco_customer_churn.csv`.

## How to run

1. `notebooks/01_eda.ipynb`: exploratory data analysis and preprocessing (creates `X_train`, `X_test`, `y_train`, `y_test`).
2. `notebooks/model1.ipynb`: Linear Regression and Random Forest.
3. `notebooks/02_neural_network.ipynb`: trains the neural network.
4. `notebooks/03_evaluation.ipynb`: runs `model1.ipynb` and `02_neural_network.ipynb` with `%run` and evaluates the 3 models on the test set.

## Preprocessing

- Features: `InternetService`, `OnlineSecurity`, `TechSupport`, `MonthlyCharges` (chosen from the correlation analysis of the services).
- Encoding: Yes/No columns to 1/0 (`No internet service` = 0), one-hot encoding for `InternetService`.
- Split: 80% train / 20% test, stratified (26.5% churn in both).
- Scaling: `StandardScaler` on `MonthlyCharges` (fit on train only).

## Models

- **Linear Regression** and **Random Forest** (`n_estimators=200`, `max_depth=6`, `class_weight='balanced'`) in `model1.ipynb`.
- **Neural network (PyTorch)**, as in the Big Blue neural networks module: 6 inputs → 270 hidden units (ReLU, dropout 0.1) → 1 output with sigmoid (probability that the customer churns). Loss: `BCELoss` · optimizer: Adam (lr = 0.001) · batch size 32 · 100 epochs.
