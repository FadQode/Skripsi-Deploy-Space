from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

MODEL_ID = "FadQ/indobert-bloom-finetune"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
model.eval()

def predict_label(text: str):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    with torch.no_grad():
        outputs = model(**inputs)
        label_id = outputs.logits.argmax(dim=-1).item()

    return label_id