# Text-Classifier
A supervised machine learning and transformer fine-tuning project that classifies real customer support tickets into the right department queue, compares a classical TF-IDF baseline against a fine-tuned **DistilBERT** model, analyses errors, and publishes a hosted Gradio demo.

## Week 4: Publish Model Card & Live Gradio Demo
- **Live Gradio Demo (Hugging Face Spaces):** [https://huggingface.co/spaces/MohammadRushaan/support-ticket-classifier](https://huggingface.co/spaces/MohammadRushaan/support-ticket-classifier)
- **Published Model & Model Card (Hugging Face Hub):** [https://huggingface.co/MohammadRushaan/distilbert-support-ticket-classifier](https://huggingface.co/MohammadRushaan/distilbert-support-ticket-classifier)
- **Demo Video:** *(Add your Loom / Drive / YouTube link here after recording)*
- **Problem & Data:**
  - **Problem:** Automatically route incoming English customer support tickets (subject + body) into 5 department queues (`Billing and Payments`, `Customer Service`, `IT Support`, `Product Support`, `Technical Support`) while flagging low-confidence ambiguous tickets for human review.
  - **Data:** `Tobi-Bueck/customer-support-tickets` filtered to English (`en`), deduplicated, combining `subject + body`, top 5 queues (**20,111 clean tickets**).
  - **Splits (Leak-Free, Stratified `random_state=42`):** `14,077` train (70%) / `3,017` val (15%) / `3,017` test (15%).
- **What I built:**
  1. Pushed the winning **Week 3 Run #5 DistilBERT** checkpoint (`56.84%` Accuracy, `58.31%` Macro-F1, `56.77%` Weighted-F1) and tokenizer (`268 MB`) to the **Hugging Face Hub** with a full YAML-tagged **Model Card (`README.md`)** covering metrics, inference code, training setup, and limitations.
  2. Built and deployed a permanent interactive **Gradio** web app (`week4/app.py` + `week4/requirements.txt`) on **Hugging Face Spaces (ZeroGPU Free)** featuring:
     - The exact **greeting-cleanup regex** from Week 3 Run #5 to prevent spurious `Customer Service` bias.
     - A **`< 0.55` confidence human-triage safeguard** (*"Needs Human Triage"*) derived from Week 3 error analysis (**80% of sampled errors had confidence `< 0.55`**).
     - Interactive queue probability bar charts and 3 pre-loaded example tickets (Billing, IT, and an ambiguous integration issue).
- **How to run it:**
  - **Live in browser:** Open [support-ticket-classifier on Hugging Face Spaces](https://huggingface.co/spaces/MohammadRushaan/support-ticket-classifier), enter a ticket subject and body (or click one of the 3 example rows), and hit **Submit**.
  - **Locally:**
    ```bash
    pip install -r week4/requirements.txt
    python week4/app.py
    ```
  - **Direct Python inference:** Load `MohammadRushaan/distilbert-support-ticket-classifier` via `transformers.AutoModelForSequenceClassification` and `AutoTokenizer` (snippet on the Hugging Face Model Card).
- **What was hard and how I fixed it:**
  1. **Hugging Face Hub `403 Forbidden` push error:** Initial `push_to_hub()` failed because the placeholder `"YOUR_HF_USERNAME"` was still set instead of my authorized namespace. *Fix:* Updated `HF_REPO_ID` to `"MohammadRushaan/distilbert-support-ticket-classifier"` after authenticating via device OAuth, and pushed both weights and tokenizer cleanly.
  2. **Free-tier Space hardware shift to ZeroGPU:** Hugging Face defaults free Gradio Spaces to **ZeroGPU (Free)** rather than CPU Basic, which expects GPU execution decoration. *Fix:* Added `import spaces` and decorated `classify_ticket` with `@spaces.GPU`.
  3. **Gradio 6.34 SSR proxy startup crash (`ValueError: Invalid file descriptor: -1`):** Even though the model downloaded and loaded all 104 weights cleanly, the Node SSR proxy threw an `asyncio` file descriptor error during `demo.launch()` causing a `Runtime error` badge. *Fix:* Launched with `demo.launch(ssr_mode=False)`, bringing the Space straight to green **`Running on ZERO`**.

---

### Final Results (Exact Same `3,017` Held-Out Test Tickets)

| Model | Accuracy | Macro-F1 | Weighted-F1 | Key Finding |
| :--- | :---: | :---: | :---: | :--- |
| Week 1: TF-IDF + Balanced LogReg | 53.96% | 55.37% | 54.19% | Strong classical baseline (`class_weight="balanced"`) |
| Week 2 Run #1: DistilBERT (Unweighted, 3 ep) | 52.07% | 49.99% | 50.33% | Majority-class bias toward *Technical Support* |
| Week 2 Run #2: DistilBERT (`WeightedTrainer`, 4 ep, `wd=0.01`) | 53.03% | 54.72% | 52.77% | Fixed imbalance (+4.73% Macro-F1 vs. Run #1) |
| Week 3 Run #3: Weighted + `label_smoothing=0.1` + `wd=0.05` | 50.71% | 52.28% | 50.51% | Flattened overfitting, but over-regularized |
| Week 3 Run #4: Greeting cleanup + `batch_size=32`, 4 ep, `wd=0.03` | 51.51% | 52.78% | 51.26% | Under-trained (`1,760` gradient steps) |
| **Week 3 Run #5: Greeting cleanup + `batch_size=16`, 5 ep, `wd=0.02` (Published)** | **56.84%** | **58.31%** | **56.77%** | **WINNER — +2.94% Macro-F1 over TF-IDF** |

### Limitations & Safeguards
- **Queue Overlap (53.3% of sampled errors):** Tickets spanning *Technical Support*, *IT Support*, and *Product Support* often have genuine multi-queue ambiguity.
- **Label Noise (6.7% of sampled errors):** Public ticket annotations contain occasional mislabeled samples (e.g., medical data encryption labeled `Billing and Payments`).
- **Confidence Safeguard:** Because **80% of sampled errors (24/30)** scored below `0.55` softmax confidence, the live demo routes predictions `< 55%` to **`Needs Human Triage`**.

### Tools
Python 3, PyTorch, Hugging Face (`transformers`, `huggingface_hub`, `spaces`), Gradio, Hugging Face Hub & Spaces (ZeroGPU), Git/GitHub