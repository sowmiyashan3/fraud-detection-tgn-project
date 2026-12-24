# Temporal Graph-Based Fraud Detection System

---

## Overview

This project implements a **Temporal Graph Network (TGN)-based fraud detection system** that models **time-evolving interactions** between cards, devices, emails, addresses, and transactions.

Traditional tabular models look at each transaction on its own. This system also remembers what every client, card, address, email, and device did before, so it can pick up **relational patterns** such as several cards suddenly sharing one address.

For the riskiest transactions, it writes an **explanation report** with the evidence behind each score. An optional **Graph + Vector RAG pipeline** adds an analysis written by a large language model.

---

## Architecture

![Architecture diagram](docs/architecture.png)

---

## Key Features

- **Temporal Graph Learning (TGN)** with a trainable memory for every node
- **Heterogeneous Graph Construction** (client, card, transaction, address, email, device)
- **Client Identification** that tells apart the card holders who share a card number group
- **Time-aware Feature Engineering** (recent activity, spending habits, behavioral signals)
- **Leakage-safe Evaluation**: chronological splits, and each transaction is scored before it enters the memory
- **Hybrid Model** that combines the TGN with **gradient-boosted trees**
- **Imbalance Handling** using **Focal Loss** and metrics suited to rare fraud
- **Attention-based Classifier** over the entities behind each transaction
- **Offline Explanation Reports** that need no API keys
- **Optional integrations**: Neo4j, Pinecone, and Google Gemini through LangChain or LlamaIndex

---

## Project Structure

```
fraud-detection-tgn-project/
├── main.py                  # Command line entry point
├── requirements.txt         # Core dependencies
├── requirements-rag.txt     # Optional: Neo4j, Pinecone, Gemini
├── .env.example             # Template for API keys
├── data/
│   ├── raw/                 # Put the IEEE-CIS CSV files here
│   └── sample/              # Synthetic data (generated)
├── docs/                    # Architecture diagram
├── outputs/                 # Model, metrics, predictions, report (generated)
├── src/
│   ├── config.py            # Columns, hyperparameters, credentials
│   ├── data/                # Loading, splitting, sample data, pipeline
│   ├── features/            # Feature engineering
│   ├── graph/               # Temporal graph builder, Neo4j storage
│   ├── models/              # TGN model, node memory, focal loss, boosted trees
│   ├── training/            # Training, evaluation, metrics
│   └── explain/             # Reports, Pinecone, LangChain, LlamaIndex
└── tests/
```

---

## Dataset

The project is built for the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data) dataset from Kaggle, using its transaction and identity files. It also includes a generator for a small **synthetic dataset** in the same format, which is used by the tests and for demos.

---

## Project Pipeline

### 1. Data Ingestion
- Load and merge the transaction and identity files
- Split by time: 70% training, 15% validation, 15% test
- Every period keeps its real fraud rate

### 2. Feature Engineering
- Identify the **client** behind a card from the card group, the address, and the day the card was first used
- Measure recent activity over the last day and week for each client, card, address, email, and device
- Compare the amount with what the client and card usually spend
- Add the dataset's own columns, and drop the anonymized V columns that nearly repeat another one
- Use only past transactions, and choose columns, categories, and scaling on the training period

### 3. Graph Construction
- Client ↔ Transaction
- Card ↔ Transaction
- Transaction ↔ Address
- Card ↔ Email
- Card ↔ Device
- Email ↔ Address

### 4. Model
- **Node memory:** a GRU keeps a state for every node and updates it after each interaction
- **Neighbor attention:** each node attends over its 10 most recent interactions
- **Classifier:** the transaction attends over its client, card, address, email, and device
- **Boosted trees:** a second model that reads the same transaction features as one wide table
- **Combination:** a logistic regression weighs the two scores by how well they did on the validation period
- **Training:** focal loss for the TGN, and early stopping for both models

### 5. Evaluation
- Rebuild the memory from past transactions, then score the test period in order
- Metrics suited to rare fraud:
  - **PR-AUC**
  - **ROC-AUC**
  - **Recall @ 1% FPR**
  - **KS Statistic**
- Each metric is reported for the combined model, the trees alone, and the TGN alone

### 6. Explanation
- Look up the history of each entity before the test period
- Find similar confirmed fraud cases
- Optionally add linked transactions from Neo4j and an analysis from Gemini

### 7. Outputs

| File | Contents |
|------|----------|
| `model.pt` | TGN weights of the best epoch and the settings used |
| `trees.joblib` | The boosted trees |
| `metrics.json` | Test metrics and validation history |
| `predictions.csv` | Fraud score for every test transaction, highest first |
| `report.md` | Explanation of the riskiest transactions |

---

## Results

Results on the **test period**, the latest 15% of the IEEE-CIS transactions. The models never saw this period during training or tuning.

| Metric | Combined | Trees only | TGN only |
|--------|----------|------------|----------|
| PR-AUC | **0.532** | 0.529 | 0.484 |
| ROC-AUC | **0.906** | 0.903 | 0.881 |
| Recall @ 1% FPR | 43.7% | **43.8%** | 39.3% |
| KS Statistic | **0.658** | **0.658** | 0.598 |

About 3.5% of the test transactions are fraud, so random guessing would give a PR-AUC of 0.035.

- **Compared with the first version:** the TGN on its own, with fewer features, reached a PR-AUC of 0.397 on the same test period. Richer features, client identification, and the boosted trees raised it to 0.532.
- **What the graph adds:** the boosted trees do most of the work. Adding the TGN improves PR-AUC only slightly, from 0.529 to 0.532, and leaves recall at 1% FPR about the same.

---

## Limitations

- Scores rank transactions by risk. They are not calibrated probabilities.
- The client label is inferred from three columns, so it can be wrong for some transactions.
- The explanations describe evidence around a transaction, not the exact reasoning of the model.
- The system works on historical files. It is not a real-time service.

---

## Tech Stack

- **Language:** Python
- **Modeling:** PyTorch, PyTorch Geometric, Scikit-learn
- **Data:** Pandas, NumPy
- **Graph & Retrieval:** Neo4j, Pinecone
- **LLM & RAG:** LangChain, LlamaIndex, Google Gemini

---

## Author

**Sowmiya Shanmugamurthy**  
Master's in Computer Science  
University of Texas at Dallas
