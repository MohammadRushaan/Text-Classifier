# Text-Classifier
A supervised machine learning and transformer fine-tuning project that classifies real customer support tickets into the right department queue, compares a classical TF-IDF baseline against a fine-tuned **DistilBERT** model, analyses errors, and publishes a hosted Gradio demo.

## Week 2: Fine-Tune the Transformer (DistilBERT)
- **What I built:** A Google Colab GPU training pipeline (`week2_distilbert.ipynb`) that reloads the exact same stratified 70/15/15 split (`random_state=42`) from Week 1, tokenizes **20,111** English support tickets with `distilbert-base-uncased` (`max_length=256`, dynamic padding), and runs two controlled fine-tuning experiments on a **Tesla T4 GPU** (`fp16=True`):
  1. **Run #1 (Unweighted Baseline):** Standard Hugging Face `Trainer` (3 epochs, `lr=2e-5`).
  2. **Run #2 (Class-Weighted Improvement):** Custom `WeightedTrainer` using balanced `CrossEntropyLoss` weights computed strictly on `train_df` (4 epochs, `lr=3e-5`).
  Both runs save their best **Macro-F1** checkpoints (`./best_distilbert_model` and `./best_distilbert_weighted`), evaluate on the exact same `3,017` unseen test tickets, and are benchmarked against Week 1 in `week2/results.md`.
- **How to run it:**
  - Open `week2/week2_distilbert.ipynb` in **Google Colab**
  - Switch runtime: **Runtime → Change runtime type → T4 GPU → Save**
  - Run all cells sequentially from **Step 1** through **Step 7**
- **Results:**
  - **Run #1 (Unweighted, 3 epochs | `4m 50s`):** Achieved **52.07% Accuracy** (`0.5207`), **49.99% Macro-F1** (`0.4999`), and **50.33% Weighted-F1** (`0.5033`). While it beat TF-IDF on *Billing and Payments* (**0.7937** vs **0.7785** F1), unweighted loss caused severe majority-class bias toward *Technical Support* (**74.34% recall**), crushing *IT Support* recall down to **22.59%** (**0.3043 F1**).
  - **Run #2 (`WeightedTrainer`, 4 epochs | `6m 05s`):** Resolved the majority-class collapse—jumping **+4.73% Macro-F1** to **54.72%** (`0.5472`), **53.03% Accuracy** (`0.5303`), and **52.77% Weighted-F1** (`0.5277`). *IT Support* F1 skyrocketed **+21.03 points** (`0.3043 → 0.5146`), beating Week 1's TF-IDF baseline (**0.4566**). Overall Macro-F1 is now within **0.65%** of Week 1's `55.37%` baseline.
- **What was hard and how I fixed it:**
  1. **Compute bottleneck:** Fine-tuning a 66M-parameter transformer on a laptop CPU (Intel i5-13420H) would have taken ~3–6 hours, so training was offloaded to a free Colab **T4 GPU** with `fp16` mixed precision (~5–6 min per run).
  2. **Majority-class shortcut:** Run #1's confusion matrix revealed that unweighted Cross-Entropy loss exploited class imbalance (*Technical Support* is 34.1% vs. *IT Support* at 14.1% and *Billing* at 12.0%). I fixed this by subclassing `Trainer` into a custom **`WeightedTrainer`** with inverse-frequency class weights (`Billing: 1.662`, `Customer Service: 1.127`, `IT Support: 1.420`, `Product Support: 0.908`, `Technical Support: 0.587`).
  3. **API compatibility:** Removed the deprecated `warmup_ratio` argument in `TrainingArguments` for the latest Colab `transformers` version.

### Tools
Python 3, PyTorch, Hugging Face (`transformers`, `datasets`, `accelerate`), `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, Google Colab (Tesla T4 GPU), VS Code, Git/GitHub

---

## Explaining This Week
Week 2 demonstrates why **controlled experimentation and error diagnostics** matter more than blindly throwing a larger model at a dataset:
1. **Fair apples-to-apples comparison:** Both DistilBERT runs reuse the exact same `random_state=42` split (`Train: 14,077 | Val: 3,017 | Test: 3,017`) as Week 1.
2. **Diagnosing Run #1 → Designing Run #2:** Instead of guessing hyperparameters, the Run #1 confusion matrix pointed directly to the problem—unweighted loss over-predicting *Technical Support*. Matching Week 1's class-balanced strategy via `WeightedTrainer` immediately recovered **+4.73% Macro-F1** and **+21.03% F1 on *IT Support***.
3. **Clear momentum for Week 3:** Run #2 closes the gap to within **0.65% Macro-F1** of Week 1 (`54.72%` vs `55.37%`). In Week 3, targeted error analysis on the overlapping *Technical / Product / Customer Service* queues and model/threshold refinements will push DistilBERT decisively past the baseline.

---

## How It Works
1. **GPU Verification & Imports (`Cell 1`):** Installs `transformers`, `datasets`, and `accelerate`, imports PyTorch and Hugging Face utilities, and verifies `torch.cuda.is_available()` on a **Tesla T4 GPU**.
2. **Deterministic Split Reload (`Cell 2`):** Reloads `Tobi-Bueck/customer-support-tickets`, applies identical English filtering, `subject + body` merging, deduplication, and top-5 queue selection (`20,111` rows), recreates sorted `label2id`/`id2label` mappings (`0`–`4`), and reproduces the exact `random_state=42` stratified `70/15/15` split (`label_id` renamed to `labels`).
3. **WordPiece Tokenization & Dynamic Padding (`Cell 3`):** Loads `AutoTokenizer.from_pretrained("distilbert-base-uncased")`, truncates sequences to **`max_length=256`** (from Week 1's ~155-word EDA ceiling), removes the raw `text` column, and sets up `DataCollatorWithPadding`.
4. **Model, Metrics & `Trainer` Setup (`Cell 4`):** Loads `AutoModelForSequenceClassification` (`num_labels=5`), defines `compute_metrics` (`accuracy`, `macro_f1`, `weighted_f1`), and configures `TrainingArguments` (`lr=2e-5`, `batch_size=16`, `num_train_epochs=3`, `fp16=True`, `load_best_model_at_end=True`, `metric_for_best_model="macro_f1"`).
5. **Run #1 — Unweighted Fine-Tuning & Saving (`Cell 5`):** Trains for 3 epochs (`2,640` steps in `4m 50s`), restores the best Macro-F1 checkpoint, and saves to `./best_distilbert_model`.
6. **Run #1 — Test Evaluation & Confusion Matrix (`Cell 6`):** Evaluates on the `3,017` unseen test tickets, prints the classification report, plots the confusion matrix heatmap, and exposes the majority-class shortcut.
7. **Run #2 — `WeightedTrainer` (`Cell 7`):** Computes balanced class weights strictly on `train_df`, subclasses `Trainer.compute_loss()` with `nn.CrossEntropyLoss(weight=class_weights_tensor)`, reloads a fresh `distilbert-base-uncased` checkpoint, trains for **4 epochs** (`lr=3e-5`, `3,520` steps in `6m 05s`), evaluates on the exact same `3,017` test tickets, and saves the improved model to `./best_distilbert_weighted`.