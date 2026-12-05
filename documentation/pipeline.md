# Pipeline

```mermaid
flowchart LR
    A[data/raw/telco_customer_churn.csv] --> B[01_eda<br/>correlations, encoding, split, scaling]
    B --> C[model1<br/>Linear Regression, Random Forest]
    B --> D[02_neural_network<br/>PyTorch Net]
    C --> E[03_evaluation<br/>confusion matrix, classification report, ROC/AUC]
    D --> E
```
