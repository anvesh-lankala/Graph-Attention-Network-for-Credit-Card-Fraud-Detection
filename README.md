# Graph Attention Network for Credit Card Fraud Detection

A GATv2 graph attention network with **temporal decay edge weights** that classifies card and payment transactions as fraudulent or genuine. It is trained on a 2022 transaction graph and tested on an unseen 2024 graph of 333,915 transactions. On 2024 it reaches **ROC-AUC 0.975** and catches **86.8% of frauds** at the default threshold.

![Test results on the 2024 graph](results/figures/test_results_2024.png)

## Contents

1. [Problem statement](#problem-statement)
2. [Motivation and background](#motivation-and-background)
3. [Repository layout](#repository-layout)
4. [Dataset](#dataset)
5. [Methodology](#methodology)
6. [Results](#results)
7. [Discussion](#discussion)
8. [Limitations](#limitations)
9. [Conclusion](#conclusion)
10. [Future work](#future-work)
11. [Quickstart](#quickstart)
12. [Citation](#citation)
13. [References](#references)

## Problem statement

Given a stream of card and digital payment transactions, decide for each transaction whether it is fraudulent. We frame this as **supervised binary node classification on a transaction graph**:

- every transaction is a node with 49 features;
- two transactions are linked if they come from the same account within 7 days;
- each link carries a weight that decays with the time between the two transactions.

The model must generalise forward in time. It is trained on 2022, tuned on 2023 and tested on 2024, and each year is a separate graph, so the test transactions are never seen during training (an inductive setting). Fraud is rare (1.71% of transactions, about 57 normal for every fraud), so accuracy is meaningless and the work is judged on precision, recall, F1 and ROC-AUC for the fraud class.

The project asks three questions:

1. Does adding relational graph structure help over a model that sees each transaction alone?
2. Which temporal decay function (exponential, linear or step) works best as an edge weight?
3. How should a 57:1 class imbalance be handled in training and at decision time?

## Motivation and background

**Why graphs for fraud.** Standard fraud models such as XGBoost or rule engines score each transaction independently. Organised fraud is relational. Fraud rings share devices, IP addresses and accounts, stolen cards are used in rapid bursts, and account takeovers produce sudden high-value sequences from unfamiliar devices. A graph lets a model look at a transaction together with the transactions around it.

**Graph neural networks.** Images and text sit on regular grids or sequences. Graphs have no fixed ordering, no reference point and a variable number of neighbours per node, so ordinary CNNs and RNNs do not apply. Graph neural networks learn node embeddings through **message passing**: each layer computes messages from neighbours, aggregates them, and updates the node's representation, so `Z = f(X, A | W)` uses both the feature matrix X and the adjacency A. Stacking k layers lets a node see its k-hop neighbourhood; two layers are used here, which keeps over-smoothing in check.

**From GCN to GAT to GATv2.** A Graph Convolutional Network (GCN) averages neighbour features with fixed weights set by node degrees, and relies on homophily, the tendency of linked nodes to be alike. A Graph Attention Network (GAT) instead learns an attention weight for each neighbour, so important neighbours count more. GAT's attention is *static*: the ranking of neighbours is the same for every query node. **GATv2** fixes this by applying the non-linearity before the attention vector, which gives *dynamic* attention that depends on the query node. Multi-head attention (4 heads here) stabilises learning.

**Why temporal decay.** Fraud is frantic: a fraudster tends to spend quickly. Two transactions minutes apart on the same account say more about each other than two transactions six days apart. Encoding the time gap as a decaying edge weight lets attention favour recent neighbours, and when the weight is near zero the model falls back on the node's own features.

**Where this fits.** Fraud detection runs in three phases: real-time authorisation (milliseconds, typically XGBoost or rules), post-authorisation review of recorded transactions, and manual investigation after losses. This project targets the **post-authorisation** phase, where a graph model has time to look at neighbourhoods and where catching more fraud (recall) matters more than a few extra alerts.

## Repository layout

```
Graph-Attention-Network-for-Credit-Card-Fraud-Detection/
├── notebooks/
│   ├── 01_gatv2_fraud_detection_walkthrough.ipynb   # annotated pipeline, outputs cleared, run from scratch
│   └── 02_gatv2_fraud_detection_experiments.ipynb   # the executed run with all outputs and figures
├── examples/
│   └── gcn_cora_from_scratch.ipynb                  # example: building a GCN from scratch on Cora
├── results/
│   ├── metrics.csv                                  # numbers reported in this README
│   └── figures/                                     # figures used in this README
├── docs/
│   ├── project_report.pdf                           # written project report
│   └── project_presentation.pptx                    # project presentation (NIT Agartala, 6 Apr 2026)
├── assets/
│   └── repository_diagram.png                       # how the notebooks, pipeline, models and outputs connect
├── requirements.txt
├── LICENSE                                          # MIT
└── README.md
```

- **Notebook 01** is the step-by-step version with explanations for every stage, for reading and re-running. It also includes an optional export of the graphs to Gephi and a confusion matrix at a fixed example threshold.
- **Notebook 02** is the same pipeline as it was actually run on a Colab T4 GPU, with every output saved. All numbers below come from it.
- **`examples/gcn_cora_from_scratch.ipynb`** is not part of the fraud experiment. It is a reference for writing GNN/GCN code: a two-layer GCN built from scratch (its own graph convolution layer and symmetric adjacency normalisation) for semi-supervised node classification on the Cora citation graph. It reaches 81.5% test accuracy.

### How the pieces fit together

<p align="center">
  <img src="assets/repository_diagram.png" alt="Repository diagram: notebooks, data and graph pipeline, models, and evaluation outputs" width="650">
</p>

The diagram reads top to bottom:

1. **Notebook entry points (blue).** You start from either notebook. Both run the same pipeline; 01 is the annotated version to run from scratch, 02 is the executed run with saved outputs.
2. **Data and graph pipeline (yellow).** The Kaggle transactions are cleaned and turned into 49 features, split by year (2022 / 2023 / 2024), turned into one graph per year by linking same-account transactions within 168 hours, and given a temporal decay weight on every edge. These stages are described in [Methodology](#methodology).
3. **Models and training (green).** The two-layer GATv2 uses the graph and its decay weights; the MLP baseline uses only the node features from the split. The GCN Cora example sits beside them as a stand-alone reference for GNN code and does not use the fraud data.
4. **Evaluation and reporting (red).** Both models are evaluated on the unseen 2024 graph, which produces the numbers in [`results/metrics.csv`](results/metrics.csv) and the figures in [`results/figures/`](results/figures). The dotted line is the optional Gephi export in notebook 01, which writes the graphs to CSV for visual exploration.

## Dataset

[Fraud Detection: 1M Transactions, 7 Fraud Types](https://www.kaggle.com/datasets/sergionefedov/fraud-detection-1m-transactions-7-fraud-types) by Sergey Nefedov (Kaggle, Apache 2.0). It is a synthetic dataset built with a probabilistic model of real fraud operations.

| Property | Value |
|---|---|
| Transactions | 1,000,000 (2022 to 2024) |
| Fraudulent | 17,143 (1.71%) |
| Fraud types | card-not-present, account takeover, card-present stolen, friendly fraud, ATM fraud, money laundering, identity theft |
| Built-in patterns | 2× fraud at 00:00 to 05:00, 200 fraud rings sharing devices, IPs and emails, correlated velocity, amount and IP-risk signals |

Only `transactions.csv` is used. The other four files (account profiles, fraud patterns, network edges, time-series statistics) are not needed.

| Split | Year | Nodes | Edges | Frauds |
|---|---|---|---|---|
| Train | 2022 | 333,723 | 136,528 | 5,761 |
| Validation | 2023 | 332,362 | 135,420 | not printed |
| Test | 2024 | 333,915 | 136,956 | 5,725 |

## Methodology

```mermaid
flowchart LR
    A[transactions.csv<br/>1M rows, 1.71% fraud] --> B[Cleaning and<br/>feature engineering]
    B --> C[Chronological split<br/>2022 / 2023 / 2024]
    C --> D[One graph per year<br/>same account within 168 h]
    D --> E[Temporal decay weight<br/>per edge]
    E --> F[2-layer GATv2]
    C --> G[MLP baseline<br/>no edges]
    F --> H[Evaluation on 2024]
    G --> H
```

### 1. Cleaning and feature engineering

- **Dropped:** `transaction_id`, `mcc_code` (duplicates merchant category), `hour_of_day` and `day_of_week` (replaced by cyclical features), and `fraud_pattern` (it names the fraud type, so it would leak the label).
- **One-hot encoded:** device type (5), merchant category (14), merchant country (11).
- **Time features:** `time_elapsed_hours` since 1 Jan 2022, plus sine and cosine encodings of hour of day, day of week and month, so that 23:00 sits next to 00:00 and December next to January.
- **Skew and scale:** `log1p` on amount, credit limit, 1-hour velocity, time since last transaction and amount-vs-average ratio, then `RobustScaler` (median and IQR, robust to outliers). Each scaler is fit on 2022 only and applied to all years, which avoids leakage from the future.
- **IP risk score** divided by 100 into [0, 1].

The result is a 49-dimensional feature vector per transaction.

### 2. Graph construction

For each year, a self-join on `account_id` links every pair of transactions from the same account whose timestamps are at most 168 hours (7 days) apart, excluding self-pairs. Edges are stored in both directions, giving an undirected graph. The three yearly graphs are built independently.

### 3. Temporal decay weights

For an edge with time gap Δt in hours, three weightings are computed and each is tried in a separate experiment:

| Decay | Formula | Idea |
|---|---|---|
| Exponential | `w = exp(-λ·Δt)`, λ = 0.1 | smooth, fast fall-off |
| Linear | `w = max(0, 1 - Δt / 168)` | proportional to remaining time in the window |
| Step | 1.0 if Δt ≤ 24 h, 0.75 if ≤ 72 h, 0.5 if ≤ 120 h, else 0.25 | business-rule buckets |

The weight is packaged as a one-dimensional edge attribute in a PyTorch Geometric `Data` object.

### 4. Model: GATv2 with edge weights

```
GATv2Conv(49 → 16, heads=4, edge_dim=1)   → 64 features
ELU → Dropout(0.3)
GATv2Conv(64 → 16, heads=1, edge_dim=1)   → 16 features
ELU
Linear(16 → 1)                            → fraud logit
```

With `edge_dim=1`, `GATv2Conv` projects the decay weight and adds it inside the attention score, so the attention coefficient for neighbour j of node i is

```
e_ij = aᵀ · LeakyReLU(W_s h_i + W_t h_j + W_e w_ij)
α_ij = softmax over neighbours j of e_ij
```

### 5. Baseline: MLP without the graph

`Linear(49 → 64) → ELU → Dropout(0.3) → Linear(64 → 16) → ELU → Linear(16 → 1)`. It has the same widths as the GATv2 and the same 16-dimensional bottleneck, but never sees edges, so it isolates the contribution of the graph.

### 6. Class imbalance

Training uses `BCEWithLogitsLoss` with `pos_weight = 327,962 / 5,761 = 56.93`, so missing a fraud costs about 57 times as much as a false alarm. The notebooks also sweep the decision threshold along the precision-recall curve to show the trade-off.

### 7. Training and evaluation

- Full-batch training on each yearly graph, AdamW (learning rate 1e-3, weight decay 1e-4).
- Early stopping on validation F1 with patience 20, keeping the best checkpoint.
- Epoch budgets: 200 for exponential, 100 for linear and step, 150 for the MLP.
- Metrics on 2024: precision, recall, F1 and ROC-AUC for the fraud class, a confusion matrix, and t-SNE projections of the 16-dimensional hidden layer (2,500 fraud + 2,500 normal, and 10,000 at the natural ratio).

## Results

All numbers come from the saved outputs of [notebook 02](notebooks/02_gatv2_fraud_detection_experiments.ipynb) (one run, no fixed seed) and are also in [`results/metrics.csv`](results/metrics.csv).

| Model | Epochs | Best validation F1 (2023, threshold 0.5) | Test ROC-AUC (2024) | Test precision / recall / F1 (threshold 0.5) |
|---|---|---|---|---|
| GATv2 + exponential decay | 200 | 0.363 | **0.975** | 0.279 / **0.868** / 0.422 |
| GATv2 + linear decay | 100 | 0.293 | – | – |
| GATv2 + step decay | 100 | 0.314 | – | – |
| MLP, no graph | 150 | **0.382** | – | – |

- **Detection on 2024 (exponential model, threshold 0.5):** 4,971 of 5,725 frauds caught (86.8% recall), and 12,841 of 328,190 normal transactions flagged (3.9% false-positive rate).
- **Learning curve:** validation ROC-AUC rose from 0.24 at epoch 1 to 0.976 at epoch 200, and validation F1 was still rising when training stopped.
- **Threshold trade-off:** raising the threshold trades recall for precision. Chosen on the 2024 labels, the F1-maximising threshold gives F1 0.65 (precision 0.67, recall 0.63) for the exponential model and 0.57 for the linear model. These are upper bounds, because the threshold was picked on the test set.

![t-SNE of 16-dimensional hidden embeddings](results/figures/tsne_balanced_2024.png)

*t-SNE of the 16-dimensional hidden layer for 2,500 fraud and 2,500 normal transactions from 2024 (raw features: 2022 sample). The exponential model's balanced plot is not shown because the run coloured it with labels from a different sample; notebook 01 contains the corrected code.*

## Discussion

**The graph-free baseline held its own.** The MLP reached a higher validation F1 (0.382) than any GATv2 variant, and its embeddings separate fraud from normal more cleanly in the t-SNE plots. On this data, the node features carry most of the signal. The most likely reason is graph sparsity: about 136,000 edges for 333,000 nodes is roughly 0.4 edges per transaction, so many nodes have no neighbours, and for those the GATv2 reduces to a model of the node's own features. The same-account, 7-day rule captures repeat behaviour within one account but not fraud rings that span accounts, which the dataset links through shared devices, IPs and emails.

**Decay functions cannot yet be ranked.** The exponential model scored best among the GATv2 variants on validation, but it also trained for twice as many epochs, and no run reached early stopping. Linear and step were still improving at epoch 100. The comparison is therefore confounded by training length.

**Recall-heavy by design.** The large positive weight pushes the model to flag anything suspicious: at threshold 0.5 it catches 87% of fraud with 28% precision. For post-authorisation review, where a missed fraud becomes a direct loss and a false alert costs only review time, this is a reasonable operating point, and the threshold curve shows how to move along the trade-off.

**ROC-AUC flatters imbalanced problems.** A 0.975 ROC-AUC alongside an F1 of 0.42 is typical at a 1.7% positive rate. Precision-recall metrics such as AUPRC are the more informative summary here.

## Limitations

- **Single run, no seed.** Results come from one run without a fixed random seed, so their variance is unknown.
- **Unequal training budgets.** The four models trained for 100 to 200 epochs, and none converged under early stopping.
- **Incomplete test evaluation.** Only the exponential model was scored on 2024 at a fixed threshold; the MLP, linear and step models have validation scores only. AUPRC was not computed.
- **Threshold chosen on test data.** The threshold sweeps used the 2024 labels; a fair operating point should be picked on 2023.
- **No ablation of temporal decay.** There is no GATv2 run with constant edge weights, so the gain from temporal decay specifically is untested.
- **Sparse, homogeneous graph.** Edges use only `account_id` within 7 days; device, IP and merchant links are unused.
- **Synthetic data.** The dataset is generated, so real fraud may behave differently.
- **One t-SNE plot mislabelled.** In the saved run, the exponential model's balanced t-SNE uses labels from another sample. The code is fixed in notebook 01 but not re-run.

## Conclusion

This project builds an end-to-end, inductive graph learning pipeline for payment fraud: a year-by-year transaction graph with temporal decay edge weights, a GATv2 classifier and a strict chronological evaluation. Trained on 2022, the exponential-decay GATv2 generalises to 2024 with ROC-AUC 0.975 and 86.8% fraud recall. A matched MLP baseline performs at least as well on validation, which shows that a sparse, account-only graph adds little beyond strong transaction features. The more useful lesson is that the value of a GNN for fraud depends on how the graph is built.

## Future work

- **Richer graphs:** add edges for shared devices, IP addresses, emails and merchants from the dataset's other files, or move to a heterogeneous graph with account, device and merchant nodes, to capture cross-account fraud rings.
- **Fair comparison:** re-run every model with equal budgets and early stopping, over several seeds, and report mean and spread of test AUPRC, F1, precision and recall.
- **Proper operating point:** choose the decision threshold on 2023 validation and report precision at fixed recall, such as 80%.
- **Isolate temporal decay:** add a GATv2 with constant edge weights, and tune λ and the window length.
- **Imbalance methods:** compare weighted BCE with focal loss and graph-aware oversampling such as GraphSMOTE.
- **Temporal GNNs:** test models built for evolving graphs, such as TGN or TGAT, and mini-batch neighbour sampling for larger graphs.
- **Strong tabular baselines:** add XGBoost or LightGBM on the same features.
- **Explainability:** inspect attention weights or use GNNExplainer to show which neighbours drive a fraud prediction.

## Quickstart

### Google Colab (recommended)

1. Open [`notebooks/01_gatv2_fraud_detection_walkthrough.ipynb`](notebooks/01_gatv2_fraud_detection_walkthrough.ipynb) in Colab and select a T4 GPU runtime (Runtime → Change runtime type).
2. Create a Kaggle API token ([instructions](https://www.kaggle.com/docs/api)) and add `KAGGLE_USERNAME` and `KAGGLE_KEY` as Colab secrets (the key icon in the left sidebar).
3. Run all cells. The first cell installs PyTorch Geometric, and the 40 MB dataset downloads automatically.

### Local

```bash
git clone https://github.com/anvesh-lankala/Graph-Attention-Network-for-Credit-Card-Fraud-Detection.git
cd Graph-Attention-Network-for-Credit-Card-Fraud-Detection
pip install -r requirements.txt     # install torch for your CUDA version first
mkdir -p ~/.kaggle && cp /path/to/kaggle.json ~/.kaggle/
jupyter notebook notebooks/01_gatv2_fraud_detection_walkthrough.ipynb
```

Skip the Colab secrets cell when running locally; the notebook downloads and unzips the dataset itself. The original runs used a Colab T4 GPU and a 16 GB SageMaker instance.

## Citation

If you use this code, please cite:

```bibtex
@misc{lankala2026gatfraud,
  author       = {Lankala, Anvesh},
  title        = {Graph Attention Network for Credit Card Fraud Detection},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/anvesh-lankala/Graph-Attention-Network-for-Credit-Card-Fraud-Detection}}
}
```

## References

1. T. N. Kipf and M. Welling, "Semi-Supervised Classification with Graph Convolutional Networks," *ICLR*, 2017.
2. P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò and Y. Bengio, "Graph Attention Networks," *ICLR*, 2018.
3. S. Brody, U. Alon and E. Yahav, "How Attentive are Graph Attention Networks?" *ICLR*, 2022.
4. M. Fey and J. E. Lenssen, "Fast Graph Representation Learning with PyTorch Geometric," *ICLR Workshop on Representation Learning on Graphs and Manifolds*, 2019.
5. L. van der Maaten and G. Hinton, "Visualizing Data using t-SNE," *Journal of Machine Learning Research*, 9, 2579–2605, 2008.
6. D. Cheng, Y. Zou, S. Xiang and C. Jiang, "Graph Neural Networks for Financial Fraud Detection: A Review," [arXiv:2411.05815](https://arxiv.org/abs/2411.05815), 2024.
7. S. Nefedov, "Fraud Detection: 1M Transactions, 7 Fraud Types," [Kaggle dataset](https://www.kaggle.com/datasets/sergionefedov/fraud-detection-1m-transactions-7-fraud-types), 2024.

## License

Released under the [MIT License](LICENSE).
