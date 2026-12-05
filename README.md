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
│   ├── raw/                      # telco_customer_churn.csv (not pushed to GitHub)
│   └── processed/
├── notebooks/
│   ├── 01_eda.ipynb              # EDA and preprocessing: correlations, encoding, train/test split, scaling
│   ├── 02_neural_network.ipynb   # PyTorch neural network (training)
│   └── 03_evaluation.ipynb       # evaluation: confusion matrix, classification report, ROC/AUC
├── models/                       # saved models (not pushed to GitHub)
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

Put the dataset in `data/raw/telco_customer_churn.csv` (it is not pushed to GitHub).

## How to run

1. `notebooks/01_eda.ipynb`: exploratory data analysis and preprocessing (creates `X_train`, `X_test`, `y_train`, `y_test`).
2. `notebooks/02_neural_network.ipynb`: runs `01_eda.ipynb` with `%run` and trains the neural network.
3. `notebooks/03_evaluation.ipynb`: runs `02_neural_network.ipynb` with `%run` and evaluates the network on the test set.

## Preprocessing

- Features: `InternetService`, `OnlineSecurity`, `TechSupport`, `MonthlyCharges` (chosen from the correlation analysis of the services).
- Encoding: Yes/No columns to 1/0 (`No internet service` = 0), one-hot encoding for `InternetService`.
- Split: 80% train / 20% test, stratified (26.5% churn in both).
- Scaling: `StandardScaler` on `MonthlyCharges` (fit on train only).

## Model

**Neural network (PyTorch)**, as in the Big Blue neural networks module:

- 6 inputs → 270 hidden units (ReLU, dropout 0.1) → 1 output with sigmoid (probability that the customer churns).
- Loss: `BCELoss` (binary classification) · optimizer: Adam (lr = 0.001) · batch size 32 · 100 epochs.
- Why: the network learns non-linear combinations of the features (e.g. Fiber optic without TechSupport) and gives a churn probability for every customer.
