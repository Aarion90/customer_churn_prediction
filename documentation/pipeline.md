# Pipeline

```mermaid
flowchart LR
    A[data/raw/*.csv] --> B[src/preprocess.py<br/>clean text]
    B --> C[data/processed/processed.csv]
    C --> D[src/train.py<br/>TF-IDF + model]
    D --> E[models/model.pkl]
    D --> F[data/processed/test.csv]
    E --> G[src/evaluate.py<br/>metrics + plots]
    F --> G
    G --> H[documentation/confusion_matrix.png<br/>models/metrics.json]
```

Add model architecture diagrams and other flowcharts in this folder.
