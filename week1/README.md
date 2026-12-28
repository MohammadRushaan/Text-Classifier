# Text-Classifier
A supervised machine learning and transformer fine-tuning project that classifies real customer support tickets into the right department queue, compares a classical TF-IDF baseline against a fine-tuned **DistilBERT** model, analyses errors, and publishes a hosted Gradio demo.

## Week 1: Data and Baseline
- **What I built:** A structured Google Colab notebook (`transformer-classifier.ipynb`) that loads the `Tobi-Bueck/customer-support-tickets` dataset from Hugging Face, filters and cleans English support tickets into the top 5 queues, explores class balance and word lengths, creates a leak-free stratified 70/15/15 split (`splits/train.csv`, `splits/val.csv`, `splits/test.csv`), and trains a class-balanced `TF-IDF` + `LogisticRegression` baseline to set the bar that **DistilBERT** must beat in Week 2.
- **How to run it:**
  - Open `week1/transformer-classifier.ipynb` in **Google Colab** (or Jupyter inside VS Code with `.venv` active)
  - Run all cells sequentially from **Step 1** to **Step 6**
- **Results:** Cleaned **20,111** English support tickets across 5 queues (`Train: 14,077 | Val: 3,017 | Test: 3,017`). On the held-out test set (`3,017` tickets), the `TF-IDF` + `LogisticRegression` baseline achieved **53.96% Accuracy** (`0.5396`), **55.37% Macro-F1** (`0.5537`), and **54.19% Weighted F1** (`0.5419`).
- **What was hard and how I fixed it:** The dataset is moderately imbalanced (*Technical Support* at `34.1%` is nearly 3× larger than *Billing and Payments* at `12.0%`), and the 4 technical/support queues heavily overlap in vocabulary. I fixed this by removing exact duplicate texts before splitting, using `stratify=df["label"]` so Train/Val/Test keep identical class ratios, fitting `TfidfVectorizer` strictly on the training set to prevent data leakage, enabling `class_weight="balanced"` in `LogisticRegression`, and evaluating with **Macro-F1** + a confusion matrix instead of relying on raw accuracy alone.

### Tools
Python 3, Hugging Face `datasets`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, Google Colab, VS Code, Git/GitHub

---

## Explaining This Week
Week 1 is about **trusting your data and setting an honest benchmark** before touching a GPU or a transformer model. Jumping straight into fine-tuning `DistilBERT` without a baseline makes it impossible to know whether a complex model is actually helping or just wasting compute.

By exploring the dataset first, we discovered two facts that directly shape Week 2:
1. **Imbalance dictates our metric:** Because *Technical Support* has nearly 3× as many tickets as *Billing and Payments*, **Macro-F1** gives a fairer picture of performance across all 5 queues than raw accuracy.
2. **Word lengths dictate our token budget:** Almost every ticket ends under ~155 words, which tells us `max_length=256` tokens will fit virtually the entire dataset in DistilBERT without wasting memory on `512`.

And our baseline confusion matrix gave us a clear engineering story: keyword-heavy **Billing and Payments** tickets are already easy for `TF-IDF` (**0.7785 F1**), while **Technical Support**, **IT Support**, **Product Support**, and **Customer Service** bleed into each other (**0.4566–0.5576 F1**) because bag-of-words features cannot read full sentence context.

---

## How It Works
1. **Install & Import (`Cell 1`):** Installs Hugging Face `datasets` and imports `pandas`, `numpy`, `matplotlib`, `seaborn`, and `scikit-learn` tools for EDA, TF-IDF vectorization, modeling, and evaluation, setting a consistent `whitegrid` plotting theme.
2. **Load & Inspect Raw Dataset (`Cell 2`):** Calls `load_dataset("Tobi-Bueck/customer-support-tickets")`, converts the `"train"` split into a `pandas` DataFrame (`df_raw`), and checks shape, column names, missing values, language distribution, and raw `queue` counts before modifying anything.
3. **Cleaning & Exploratory Data Analysis (`Cell 3`):**
   - Filters to English tickets (`language == "en"`).
   - Combines `subject` and `body` into a single `text` column so the classifier reads both the headline and the full message.
   - Drops missing labels, blank texts, and exact duplicate tickets, then keeps the **top 5 most frequent ticket queues** (**20,111** clean tickets).
   - Plots a **class balance bar chart** (showing `34.1%` *Technical Support* down to `12.0%` *Billing and Payments*) and a **word-count histogram** (peaking around ~35–45 and ~80–90 words, ending under ~155 words).
4. **Stratified Train / Validation / Test Split (`Cell 4`):**
   - Builds deterministic sorted `label2id` / `id2label` dictionaries (`0` → `Billing and Payments` through `4` → `Technical Support`) so Week 2 `DistilBERT` reuses the exact same integer IDs.
   - Performs a two-stage `train_test_split(..., stratify=..., random_state=42)` yielding **Train: `14,077` (70%) | Val: `3,017` (15%) | Test: `3,017` (15%)**, verified to preserve class proportions within `0.1%` across all splits.
   - Saves `splits/train.csv`, `splits/val.csv`, and `splits/test.csv` so both models are evaluated on the exact same held-out test set.
5. **Leak-Free TF-IDF + Logistic Regression Baseline (`Cell 5`):**
   - Configures `TfidfVectorizer(max_features=10000, ngram_range=(1, 2), stop_words="english")` to capture both single words and 2-word phrases.
   - Fits **only** on `train_df["text"]` via `.fit_transform()`, then transforms `val_df` and `test_df` via `.transform()` (`14,077 × 10,000` train matrix; `3,017 × 10,000` val and test matrices).
   - Trains `LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)` and generates predictions on validation and test sets.
6. **Evaluation & Confusion Matrix (`Cell 6`):**
   - Computes **53.96% Accuracy** and **55.37% Macro-F1** on the `3,017` held-out test tickets.
   - Prints the per-class classification report (*Billing and Payments*: `0.7785` F1 | *Technical Support*: `0.5576` F1 | *Customer Service*: `0.4931` F1 | *Product Support*: `0.4824` F1 | *IT Support*: `0.4566` F1).
   - Plots a `seaborn` confusion matrix heatmap highlighting heavy cross-confusion between *Technical*, *IT*, *Product*, and *Customer Service* queues.