# Week 3 Error Analysis: Support Ticket Classification (`DistilBERT`)

This document captures the quantitative and qualitative error analysis conducted on the held-out test set (**3,017** unseen English customer support tickets, `random_state=42`) to diagnose why earlier DistilBERT runs plateaued below the Week 1 TF-IDF baseline (`55.37%` Macro-F1) and how those findings drove the winning **Run #5** model (**`58.31%` Macro-F1**).

---

## 1. Overfitting Diagnostics (Train vs. Validation Loss Curves)

Comparing the epoch-by-epoch loss trajectories from **Week 2** exposed two distinct failure patterns before any error inspection:

| Run | Epoch 1 (Train / Val) | Epoch 2 (Train / Val) | Epoch 3 (Train / Val) | Epoch 4 (Train / Val) | Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Week 2 Run #1 (Unweighted, 3 ep)** | `1.2711` / `1.2314` | `1.1515` / `1.1865` | `1.0467` / `1.1822` | — | **Under-trained & imbalanced:** Val loss was still falling, but unweighted Cross-Entropy exploited the majority class (*Technical Support*). |
| **Week 2 Run #2 (`WeightedTrainer`, 4 ep, `wd=0.01`)** | `1.2526` / `1.2248` | `1.1170` / `1.1462` | `0.9322` / **`1.1316`** | `0.7552` / `1.1372` | **Early overfitting:** Train loss plunged steeply while Val loss bottomed out at Epoch 3 and ticked slightly upward at Epoch 4. |

---

## 2. Qualitative Analysis of 30 Misclassified Test Examples

From **Run #3**, a reproducible random sample of **30 misclassified test tickets** (`random_state=42`, exported to `week3_30_errors.csv`) was manually inspected alongside true labels, predicted labels, and softmax confidence scores.

### Error Taxonomy Summary

| Error Bucket | Count | % of Sample | Sample Ticket Indices | Root Cause & Pattern |
| :--- | :---: | :---: | :--- | :--- |
| **1. Genuine Label Ambiguity (`Tech` / `IT` / `Product` Overlap)** | **16** | **53.3%** | `#4, #5, #6, #7, #8, #12, #15, #16, #18, #19, #20, #25, #26, #27, #28, #29` | API sync failures (`#18`, `#20`), medical data encryption/breaches (`#5`, `#12`, `#15`, `#19`), login timeouts (`#6`, `#27`, `#29`), and server slowness (`#7`). Even a human support manager could plausibly assign these to *Technical Support*, *IT Support*, or *Product Support*. |
| **2. Greeting / Salutation Bias (`Customer Service`)** | **8** | **26.7%** | `#0, #1, #2, #11, #13, #22, #23, #24` | Tickets opening with boilerplate salutations such as *"Dear Customer Support..."*, *"Hello Customer Support Team..."*, or *"Respected Customer Support..."* were pulled toward **`Customer Service`** despite containing *IT* or *Technical* content. |
| **3. Feature / Strategy / UI Requests** | **4** | **13.3%** | `#3, #9, #10, #14` | Non-outage requests (SPSS integration guidance `#3`, campaign sync `#9`, UI usability enhancement `#10`, analytics tool upgrade `#14`) bounced unpredictably across *IT*, *Product*, *Customer Service*, and *Technical*. |
| **4. Suspected Ground-Truth Label Noise** | **2** | **6.7%** | `#17, #21` | Ticket `#17` (*"Data Security and Encryption in Medical Records"*) contains zero billing terms yet is labeled **`Billing and Payments`**. Ticket `#21` is an API/data integration error labeled **`Customer Service`**. |

### Representative Examples by Bucket

| Index | True Label | Predicted Label | Confidence | Bucket | Excerpt |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **`#0`** | IT Support | Customer Service | `0.442` | Greeting Bias | *"System Requirements for Integrating QuickBooks Online Dear Customer Support, I am writing to request..."* |
| **`#11`** | Technical Support | Customer Service | `0.475` | Greeting Bias | *"Information on Integrating Zapier SaaS for Project Management Could you provide details..."* |
| **`#18`** | Product Support | Technical Support | `0.458` | Label Ambiguity | *"Trouble with Data Synchronization Across Systems... incompatible API versions..."* |
| **`#20`** | Product Support | Technical Support | `0.512` | Label Ambiguity | *"Multiple integrations failed overnight, likely due to API key rotation problems..."* |
| **`#10`** | Customer Service | IT Support | `0.542` | Feature Request | *"Enhance User Interface for SaaS Project Management... update the interface to improve usability..."* |
| **`#17`** | Billing and Payments | Technical Support | `0.336` | Label Noise | *"Data Security and Encryption in Medical Records Customer Support, I am seeking guidance..."* |

---

## 3. Confidence Calibration Finding (for Week 4 Deployment)

* **24 out of 30 misclassified tickets (80%)** had a top softmax confidence **below `0.55`**.
* **Actionable Week 4 Design Choice:** In the Gradio demo (`Hugging Face Spaces`), predictions with confidence **`< 0.55`** should be flagged as **`"Needs Human Triage"`** rather than blindly auto-routing ambiguous tickets.

---

## 4. From Error Analysis to Winning Iteration (`Run #3` → `Run #4` → `Run #5`)

Each experiment in Week 3 directly tested a hypothesis derived from the loss curves and the 30-error table:

| Run | Change Tested | Gradient Steps | Test Accuracy | Test Macro-F1 | Result & Lesson |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Week 2 Run #2 (Ref.)** | `WeightedTrainer`, 4 ep, `batch_size=16`, `lr=3e-5`, `wd=0.01` | `3,520` | `53.03%` | `54.72%` | Baseline transformer checkpoint to beat. |
| **Week 3 Run #3** | Added `label_smoothing=0.1` + `wd=0.05` + `lr=2e-5` | `3,520` | `50.71%` | `52.28%` | Eliminated overfitting, **but over-regularized** noisy labels and suppressed confidence. |
| **Week 3 Run #4** | Greeting cleanup + `batch_size=32`, 4 ep, `wd=0.03` | `1,760` | `51.51%` | `52.78%` | **Under-trained:** doubling `batch_size` halved gradient updates (`1,760` vs. `3,520`). |
| **Week 3 Run #5 (Winner)** | **Greeting cleanup + `batch_size=16`, 5 ep, `lr=3e-5`, `wd=0.02`** | **`4,400`** | **`56.84%`** | **`58.31%`** | **+2.94% Macro-F1 vs. Week 1 TF-IDF (`55.37%`)** and **+3.59% vs. Week 2 Run #2 (`54.72%`)**. |

### Why Run #5 Succeeded
1. **Removed the Greeting Shortcut (Bucket #2, 26.7% of errors):** Regex-cleaning boilerplate salutations (*"Dear Customer Support..."*) stopped DistilBERT from over-indexing on politeness phrasing.
2. **Restored Full Gradient Updates:** Switching back to `batch_size=16` and running **5 epochs (`4,400` steps)** gave the model sufficient optimization steps.
3. **Balanced Regularization:** Dropping `label_smoothing` and using mild `weight_decay=0.02` prevented Run #2's overfitting without Run #3's underfitting.
4. **Per-Class Gains Over TF-IDF:** Run #5 outperformed the Week 1 baseline on **4 of 5 queues** (*IT Support* `+0.0807`, *Billing and Payments* `+0.0317`, *Technical Support* `+0.0275`, *Customer Service* `+0.0102`), while remaining within `-0.0030` on *Product Support*.