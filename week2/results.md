# Week 2 Results: DistilBERT (Unweighted vs. Class-Weighted) vs. TF-IDF Baseline

Evaluated on the exact same held-out test set (**3,017** unseen English customer support tickets, `random_state=42`, stratified 70/15/15 split).

---

## Overall Test Comparison

| Model | Accuracy | Macro-F1 | Weighted-F1 | Key Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **Week 1: TF-IDF + LogisticRegression** | **53.96%** (`0.5396`) | **55.37%** (`0.5537`) | **54.19%** (`0.5419`) | `class_weight="balanced"`, 10k 1–2 grams |
| **Week 2 Run #1: DistilBERT (Unweighted, 3 ep)** | 52.07% (`0.5207`) | 49.99% (`0.4999`) | 50.33% (`0.5033`) | Over-predicted *Technical Support* (74.3% recall) |
| **Week 2 Run #2: DistilBERT (`WeightedTrainer`, 4 ep)** | **53.03%** (`0.5303`) | **54.72%** (`0.5472`) | **52.77%** (`0.5277`) | **+4.73% Macro-F1** vs. Run #1; **-0.65%** vs. TF-IDF |

---

## Run #2 Training Progression (`WeightedTrainer`, 4 Epochs on T4 GPU)

| Epoch | Training Loss | Validation Loss | Accuracy | Macro-F1 | Weighted-F1 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1.252648 | 1.224791 | 42.09% | 44.14% | 42.27% |
| 2 | 1.117013 | 1.146210 | 46.27% | 48.89% | 46.31% |
| 3 | 0.932164 | **1.131586** | 47.90% | 49.92% | 47.59% |
| 4 | 0.755230 | 1.137184 | **51.67%** | **53.64%** | **51.54%** |

*Runtime:* `6m 05s` (`3,520` steps) with `fp16=True` on a Google Colab Tesla T4 GPU.  
*Balanced class weights (computed on `train_df` only):* `Billing and Payments: 1.662`, `Customer Service: 1.127`, `IT Support: 1.420`, `Product Support: 0.908`, `Technical Support: 0.587`.

---

## Per-Class Test F1 Comparison

| Class | Support | TF-IDF Baseline F1 | Run #1 Unweighted F1 | Run #2 Weighted F1 | Run #2 vs. Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Billing and Payments** | 363 | **0.7785** | 0.7937 | 0.7782 | -0.0003 |
| **Customer Service** | 536 | **0.4931** | 0.3872 | 0.4656 | -0.0275 |
| **IT Support** | 425 | 0.4566 | 0.3043 | **0.5146** | **+0.0580** |
| **Product Support** | 664 | **0.4824** | 0.4117 | 0.4512 | -0.0312 |
| **Technical Support** | 1,029 | 0.5576 | **0.6026** | 0.5264 | -0.0312 |

---

## Key Diagnostic Takeaway
1. **Hypothesis Confirmed:** Adding balanced class weights via a custom `WeightedTrainer` (`nn.CrossEntropyLoss(weight=class_weights_tensor)`) completely resolved Run #1's majority-class collapse, boosting **Macro-F1 by +4.73 points** (`49.99% → 54.72%`) and **IT Support F1 by +21.03 points** (`0.3043 → 0.5146`).
2. **Next Step (Week 3):** Run #2 is now within **0.65% Macro-F1** of Week 1's TF-IDF baseline (`54.72%` vs `55.37%`). In Week 3 we'll inspect actual misclassified tickets across the overlapping queues (*Technical*, *Product*, *Customer Service*), apply targeted improvements, and push past the baseline.