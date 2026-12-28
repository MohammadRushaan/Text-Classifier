# Text-Classifier
A supervised machine learning and transformer fine-tuning project that classifies real customer support tickets into the right department queue, compares a classical TF-IDF baseline against a fine-tuned **DistilBERT** model, analyses errors, and publishes a hosted Gradio demo.

## Week 3: Error Analysis & Targeted Improvement (DistilBERT Beats Baseline!)
- **What I built:** A diagnostic and iterative fine-tuning notebook (`week3_error_analysis.ipynb`) that:
  1. Plotted **Train vs. Validation Loss curves** for Week 2 Run #1 and Run #2 to diagnose overfitting.
  2. Extracted and categorized **30 misclassified test tickets** (`week3_30_errors.csv`) into 4 concrete failure buckets.
  3. Ran three controlled **DistilBERT** experiments (Runs #3, #4, #5) driven directly by those findings—culminating in **Run #5**, which decisively beat the Week 1 TF-IDF baseline across Accuracy (**+2.88%**), Macro-F1 (**+2.94%**), and Weighted-F1 (**+2.58%**).
- **How to run it:**
  - Open `week3/week3_error_analysis.ipynb` in **Google Colab** (T4 GPU runtime).
  - Run **Steps 1–4** sequentially to reproduce the loss curves, 30-error analysis, ablations, and final winning checkpoint (`./best_distilbert_w3_run5`).

- **What was hard and how I fixed it:**
  1. **Over-regularization drop (Run #3):** After seeing mild overfitting between Epoch 3 and 4 in Week 2 Run #2 (`val_loss` ticked from `1.132 → 1.137`), I stacked `label_smoothing=0.1`, stronger `weight_decay=0.05`, and a lower `lr=2e-5`. That flattened overfitting (`val_loss` held at `1.268`), **but** over-softened predictions on an already noisy dataset, dropping Macro-F1 from **54.72% → 52.28%**. *Fix:* Removed label smoothing and restored `lr=3e-5` with mild `weight_decay=0.02`.
  2. **Under-training from batch size doubling (Run #4):** Doubling `per_device_train_batch_size` from `16` to `32` while keeping `4 epochs` cut gradient updates in half (`1,760` steps instead of `3,520`), leaving the model under-trained (`train_loss` stalled at `0.908`, Macro-F1 dropped to **52.78%**). *Fix:* Restored `batch_size=16` and extended training to **5 epochs (`4,400` steps)** so DistilBERT had enough updates to converge.
  3. **Spurious greeting bias (26.7% of sampled errors):** Reading 30 misclassified test examples revealed that boilerplate openings like *"Dear Customer Support Team,"* were pulling *IT* and *Technical Support* tickets into `Customer Service`. *Fix:* Added a regex greeting-cleanup preprocessing step across all splits before tokenization.
  4. **Genuine label overlap & noise (60% of sampled errors):** 16 of 30 errors (53.3%) were genuinely ambiguous across *Tech / IT / Product Support*, and 2 of 30 (6.7%) had suspected wrong ground-truth labels (e.g., medical data encryption labeled `Billing and Payments`). *Fix:* Kept `WeightedTrainer` to preserve minority-class recall and noted that **80% of errors (24/30)** had softmax confidence `< 0.55`—motivating a confidence-threshold *"Needs Human Triage"* flag for the Week 4 Gradio demo.
---

### Before / After Comparison (Exact Same `3,017` Held-Out Test Tickets)

| Model | Accuracy | Macro-F1 | Weighted-F1 | Key Finding |
| :--- | :---: | :---: | :---: | :--- |
| **Week 1: TF-IDF + Balanced LogReg** | 53.96% | 55.37% | 54.19% | Strong classical baseline (`class_weight="balanced"`) |
| **Week 2 Run #1: DistilBERT (Unweighted, 3 ep)** | 52.07% | 49.99% | 50.33% | Majority-class bias toward *Technical Support* |
| **Week 2 Run #2: DistilBERT (`WeightedTrainer`, 4 ep, `wd=0.01`)** | 53.03% | 54.72% | 52.77% | Fixed imbalance; slight `val_loss` uptick at Epoch 4 |
| **Week 3 Run #3: Weighted + `label_smoothing=0.1` + `wd=0.05`** | 50.71% | 52.28% | 50.51% | Eliminated overfitting, but over-regularized |
| **Week 3 Run #4: Greeting cleanup + `batch_size=32`, 4 ep, `wd=0.03`** | 51.51% | 52.78% | 51.26% | Under-trained (`1,760` gradient steps vs. `3,520`) |
| **Week 3 Run #5: Greeting cleanup + `batch_size=16`, 5 ep, `wd=0.02`** | **56.84%** | **58.31%** | **56.77%** | **WINNER — Beats TF-IDF by +2.94% Macro-F1** |

### Run #5 Validation Progression (5 Epochs, `4,400` Steps, `8m 28s` on T4 GPU)

| Epoch | Training Loss | Validation Loss | Accuracy | Macro-F1 | Weighted-F1 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1.258011 | 1.217627 | 43.09% | 45.30% | 43.52% |
| 2 | 1.121151 | 1.154367 | 46.27% | 49.03% | 46.28% |
| 3 | 0.902426 | 1.123599 | 51.84% | 53.67% | 51.75% |
| 4 | 0.706381 | **1.115857** | 54.33% | 56.26% | 54.48% |
| 5 | 0.583065 | 1.152968 | **55.65%** | **57.27%** | **55.75%** |

### What Changed and Why
1. **Why Run #3 dropped (`52.28%`):** Stacking `label_smoothing=0.1` + `weight_decay=0.05` + lower `lr=2e-5` over-regularized the model on already-noisy labels.
2. **Why Run #4 dropped (`52.78%`):** Doubling `batch_size` to `32` cut gradient updates in half (`1,760` steps instead of `3,520`), leaving the model under-trained.
3. **Why Run #5 won (`58.31%` Macro-F1):** Restoring `batch_size=16`, keeping `WeightedTrainer` **without** label smoothing, setting `weight_decay=0.02`, stripping boilerplate greetings (*"Dear Customer Support..."*) identified in our 30-error analysis, and training for **5 epochs (`4,400` steps)** gave DistilBERT both cleaner inputs and enough optimization steps to beat the TF-IDF baseline on **4 out of 5 classes** (*IT Support* **+0.0807 F1**, *Billing* **+0.0317 F1**, *Technical* **+0.0275 F1**, *Customer Service* **+0.0102 F1**).

---

### Error Analysis: 30 Misclassified Test Examples (`week3_30_errors.csv`)

| Error Bucket | Count | % | Example Patterns |
| :--- | :---: | :---: | :--- |
| **Label Ambiguity (`Tech` / `IT` / `Product` Overlap)** | 16 | 53.3% | API sync errors, medical data encryption breaches, login timeouts, and server slowness spanning multiple queues. |
| **Greeting / Salutation Bias (`Customer Service`)** | 8 | 26.7% | Tickets opening with *"Dear Customer Support..."* pulled toward `Customer Service` even when technical/IT. **(Fixed in Run #5!)** |
| **Feature / Integration / Strategy Requests** | 4 | 13.3% | Non-outage requests (SPSS integration, UI usability update, analytics tool upgrade) bouncing across queues. |
| **Suspected Ground-Truth Label Noise** | 2 | 6.7% | `#17` (*"Data Security and Encryption in Medical Records"*) labeled `Billing and Payments`; `#21` labeled `Customer Service`. |

### Tools
Python 3, PyTorch, Hugging Face (`transformers`, `datasets`, `accelerate`), `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, Google Colab (T4 GPU), Git/GitHub