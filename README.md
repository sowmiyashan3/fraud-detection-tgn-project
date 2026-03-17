# Temporal Graph-Based Fraud Detection System

---

## Overview

This project implements a **Temporal Graph Network (TGN)-based fraud detection system** that models **time-evolving interactions** between entities such as cards, devices, emails, addresses, and transactions.

Unlike traditional tabular models, this approach captures **dynamic relational patterns**, significantly improving fraud detection performance in **highly imbalanced financial datasets**.

Additionally, the system integrates a **Graph + Vector RAG pipeline** to generate **interpretable fraud explanations** using large language models.

---

## Architecture

The system follows a **temporal graph learning + retrieval architecture**:

<img width="1536" height="1024" alt="image" src="https://github.com/user-attachments/assets/27ab262a-8e14-4d92-a16c-495a09ed522d" />
---

## Key Features

- **Temporal Graph Learning (TGN)** for modeling dynamic interactions  
- **Heterogeneous Graph Construction** (card, email, device, address, transaction)  
- **Time-aware Feature Engineering** (velocity, frequency, behavioral signals)  
- **Imbalance Handling** using **Focal Loss + Negative Sampling**  
- **Attention-based Classifier** on temporal embeddings  
- **Neo4j Graph Database** for relationship storage  
- **Vector Search (FAISS / Pinecone)** for similarity retrieval  
- **Graph RAG Pipeline** for explainable fraud insights  

---

## Project Pipeline

### 1. Data Ingestion
- Load transaction and identity datasets  
- Merge datasets and apply smart sampling to handle imbalance  

### 2. Feature Engineering
- Generate behavioral and temporal features:
  - Transaction velocity  
  - Frequency counts  
  - Time-based signals (hour, weekend, night)  
  - Aggregated behavioral features  

### 3. Graph Construction
- Build a **multi-entity graph**:
  - Card ↔ Transaction  
  - Transaction ↔ Address  
  - Card ↔ Email  
  - Card ↔ Device  

### 4. Model Training
- Train **Temporal Graph Network (TGN)**  
- Generate dynamic node embeddings  
- Use **Attention-based MLP classifier**  
- Optimize using **Focal Loss**  

### 5. Evaluation
- Chronological train–validation split (prevents leakage)  
- Metrics:
  - **PR-AUC**
  - **Recall @ 1% FPR**
  - **KS Statistic**

### 6. Inference
- Generate fraud scores for transactions  
- Update temporal memory sequentially  

### 7. Graph Storage
- Store predictions and relationships in **Neo4j**  

### 8. RAG-Based Explanation
- Retrieve similar fraud patterns via vector search  
- Query graph relationships  
- Generate explanations using LLMs  

---

## Performance

| Metric            | Value    |
|-------------------|----------|
| PR-AUC            | **0.45** |
| Recall @ 1% FPR   | **38%**  |
| KS Statistic      | **0.51** |

---

## Tech Stack

### Languages & Frameworks
- Python  
- PyTorch  
- PyTorch Geometric  

### Libraries
- Scikit-learn  
- Pandas  
- NumPy  

### Graph & Retrieval
- Neo4j  
- FAISS / Pinecone  

### LLM & RAG
- LangChain  
- LlamaIndex  
- Google Gemini  

---

## Applications

This system can be used for:

- Real-time fraud detection  
- Financial risk monitoring  
- Transaction anomaly detection  
- Explainable AI for fraud analysis  
- Graph-based financial intelligence systems  

---

## Author

**Sowmiya Shanmugamurthy**  
Master’s in Computer Science  
University of Texas at Dallas
