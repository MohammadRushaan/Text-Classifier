# Customer Support Ticket Classifier (DistilBERT)

An end-to-end supervised ML and transformer fine-tuning project that classifies real English customer support tickets (subject + body) into **5 department queues**, beats a classical TF-IDF baseline by **+2.94% Macro-F1**, and deploys a live Gradio web app with a confidence-threshold human-triage safeguard.

- **Live Gradio Demo:** [Hugging Face Spaces — support-ticket-classifier](https://huggingface.co/spaces/MohammadRushaan/support-ticket-classifier)
- **Published Model & Card:** [Hugging Face Hub — distilbert-support-ticket-classifier](https://huggingface.co/MohammadRushaan/distilbert-support-ticket-classifier)
- **Repository:** [MohammadRushaan/Text-Classifier](https://github.com/MohammadRushaan/Text-Classifier)

Built by **Mohammad Rushaan** (ZHCET, Aligarh Muslim University | Altrion Academy Winter Cohort 01, ML Track).

---

## Project Structure

```text
Text-Classifier/
├── week1/                  # Data cleaning, EDA, stratified 70/15/15 splits & TF-IDF baseline
├── week2/                  # DistilBERT fine-tuning (Run #1 unweighted & Run #2 WeightedTrainer)
├── week3/                  # Overfitting loss curves, 30-error taxonomy & Runs #3–#5 ablations
├── week4/                  # Gradio ZeroGPU app (app.py), requirements.txt & publish README
├── requirements.txt        # Full repository dependencies (Weeks 1–4)
└── README.md               # Project overview
```

---

## Problem & Dataset
- **Problem:** Route incoming support tickets to the correct department (`Billing and Payments`, `Customer Service`, `IT Support`, `Product Support`, `Technical Support`) while flagging uncertain predictions for human review.
- **Dataset:** [`Tobi-Bueck/customer-support-tickets`](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) filtered to English (`en`), deduplicated, combining `subject + body`, keeping the top 5 queues (**20,111 clean tickets**).
- **Stratified Splits (`random_state=42`):** `14,077` train (70%) / `3,017` val (15%) / `3,017` test (15%).

---

## Benchmark Progression (Same `3,017` Held-Out Test Tickets)

| Model | Accuracy | Macro-F1 | Weighted-F1 | Key Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| Week 1: TF-IDF + Balanced LogisticRegression | 53.96% | 55.37% | 54.19% | Strong classical baseline |
| Week 2 Run #1: DistilBERT (Unweighted, 3 ep) | 52.07% | 49.99% | 50.33% | Collapsed toward majority class |
| Week 2 Run #2: DistilBERT (`WeightedTrainer`, 4 ep, `wd=0.01`) | 53.03% | 54.72% | 52.77% | Fixed imbalance (+4.73% Macro-F1) |
| Week 3 Run #3: Weighted + `label_smoothing=0.1` + `wd=0.05` | 50.71% | 52.28% | 50.51% | Over-regularized |
| Week 3 Run #4: Greeting cleanup + `batch_size=32`, 4 ep, `wd=0.03` | 51.51% | 52.78% | 51.26% | Under-trained (`1,760` steps) |
| **Week 3 Run #5: Greeting cleanup + `batch_size=16`, 5 ep, `wd=0.02` (Published)** | **56.84%** | **58.31%** | **56.77%** | **WINNER (+2.94% Macro-F1 vs. TF-IDF)** |

### Per-Class Test F1 (Published Model vs. Baseline)

| Class | Support | Week 1 TF-IDF | Week 3 Run #5 | Delta |
| :--- | :---: | :---: | :---: | :---: |
| Billing and Payments | 363 | 0.7785 | **0.8102** | **+0.0317** |
| Customer Service | 536 | 0.4931 | **0.5033** | **+0.0102** |
| IT Support | 425 | 0.4566 | **0.5373** | **+0.0807** |
| Product Support | 664 | **0.4824** | 0.4794 | -0.0030 |
| Technical Support | 1,029 | 0.5576 | **0.5851** | **+0.0275** |

---

## Key Insights & Limitations
- **Spurious Greeting Bias (Fixed):** 26.7% of 30 sampled errors opened with *"Dear Customer Support..."*, pulling *IT* and *Technical* tickets into `Customer Service`. Stripping boilerplate greetings before tokenization resolved this shortcut.
- **Queue Overlap (53.3% of sampled errors):** Real-world tickets often span *Technical Support*, *IT Support*, and *Product Support*.
- **Label Noise (6.7% of sampled errors):** Public annotations contain occasional mislabeled entries.
- **Human-Triage Safeguard:** Since **80% of sampled errors (24/30)** had softmax confidence `< 0.55`, the live demo flags predictions below `55%` as **`Needs Human Triage`**.

---

## How to Run

### 1. Try the Live Demo
Open [support-ticket-classifier on Hugging Face Spaces](https://huggingface.co/spaces/MohammadRushaan/support-ticket-classifier).

### 2. Run Locally
```bash
git clone [https://github.com/MohammadRushaan/Text-Classifier.git](https://github.com/MohammadRushaan/Text-Classifier.git)
cd Text-Classifier
pip install -r requirements.txt
python week4/app.py
```

### 3. Reproduce Training
Run the weekly notebooks sequentially in **Google Colab (T4 GPU runtime)**:
1. `week1/transformer_classifier.ipynb` — EDA, stratified splits, TF-IDF baseline
2. `week2/week2_distilbert.ipynb` — DistilBERT fine-tuning & `WeightedTrainer`
3. `week3/week3_error_analysis.ipynb` — Loss curves, 30-error taxonomy & Run #5

---

### 3. Root requirements

```text
datasets
pandas
numpy
matplotlib
seaborn
scikit-learn
torch
transformers
accelerate
huggingface_hub
gradio
spaces
```
