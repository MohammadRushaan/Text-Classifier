import re
import torch
import spaces
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_ID = "MohammadRushaan/distilbert-support-ticket-classifier"
CONFIDENCE_THRESHOLD = 0.55  # Derived from Week 3 error analysis (80% of errors < 0.55)

# Load fine-tuned model & tokenizer directly from Hugging Face Hub
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
model.eval()

# Exact same regex greeting cleanup used in Week 3 Run #5 training
GREETING_PATTERN = re.compile(
    r"\b(dear|hello|hi|respected|to)\s+(customer\s+support(\s+team)?|support\s+team)[,:]?\s*",
    flags=re.IGNORECASE,
)

def clean_greetings(text: str) -> str:
    cleaned = GREETING_PATTERN.sub(" ", text)
    return re.sub(r"\s+", " ", cleaned).strip()

@spaces.GPU
def classify_ticket(subject: str, body: str):
    raw_text = f"{subject.strip()} {body.strip()}".strip()
    if not raw_text:
        return {}, "Please enter a ticket subject or body to classify."

    cleaned_text = clean_greetings(raw_text)
    inputs = tokenizer(
        cleaned_text,
        return_tensors="pt",
        truncation=True,
        max_length=256,
    )

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]

    # Build dictionary of {queue_name: probability} for Gradio Label bar chart
    scores = {
        model.config.id2label[i]: float(probs[i])
        for i in range(model.config.num_labels)
    }

    best_idx = int(torch.argmax(probs).item())
    best_label = model.config.id2label[best_idx]
    best_conf = float(probs[best_idx])

    if best_conf < CONFIDENCE_THRESHOLD:
        routing_msg = (
            f"Needs Human Triage (Low Confidence: {best_conf:.1%} < {CONFIDENCE_THRESHOLD:.0%} threshold). "
            f"Top guess: {best_label}."
        )
    else:
        routing_msg = (
            f"Auto-Route to: {best_label} (Confidence: {best_conf:.1%})"
        )

    return scores, routing_msg

demo = gr.Interface(
    fn=classify_ticket,
    inputs=[
        gr.Textbox(label="Ticket Subject", placeholder="e.g., Double charge on invoice #4921"),
        gr.Textbox(
            label="Ticket Body",
            lines=5,
            placeholder="Describe the customer's issue here...",
        ),
    ],
    outputs=[
        gr.Label(num_top_classes=5, label="Queue Probabilities"),
        gr.Textbox(label="Routing Decision"),
    ],
    title="Customer Support Ticket Classifier (DistilBERT)",
    description=(
        "Routes English customer support tickets into 5 department queues using a fine-tuned "
        "DistilBERT model (58.31% Macro-F1 / 56.84% Accuracy on 3,017 held-out tickets). "
        "Includes Week 3 greeting cleanup and a < 55% confidence human-triage safeguard."
    ),
    examples=[
        [
            "Duplicate charge on monthly invoice",
            "Dear Customer Support, my credit card was billed twice for subscription #8832. Please issue a refund.",
        ],
        [
            "VPN connection failing after update",
            "Hello Customer Support Team, employees cannot connect to the corporate VPN after this morning's patch.",
        ],
        [
            "System error during data integration",
            "We noticed an unexpected issue when syncing dashboards with third-party analytics tools after peak hours.",
        ],
    ],
)

if __name__ == "__main__":
    demo.launch(ssr_mode=False)