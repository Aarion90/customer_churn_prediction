# Pipeline

```mermaid
flowchart LR
    A[data/raw/telco_customer_churn.csv] --> B[01_eda<br/>correlations, encoding, split, scaling]
    B --> C[02_neural_network<br/>PyTorch Net training]
    C --> D[03_evaluation<br/>confusion matrix, classification report, ROC/AUC]
```
