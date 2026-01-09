"""
Inference service for Fine-tuned IndoBERT (sequence classification).
Uses model.config.id2label for label decoding.
"""

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from utils.constants import INDOBERT_CLASSIFIER_REPO
from services.alignment import is_aligned


# Load model and tokenizer once at module level
tokenizer = AutoTokenizer.from_pretrained(INDOBERT_CLASSIFIER_REPO)
model = AutoModelForSequenceClassification.from_pretrained(INDOBERT_CLASSIFIER_REPO)
model.eval()


def predict_bloom_label(text: str) -> str:
    """
    Predict Bloom label for a single text input.
    Uses model.config.id2label for decoding.
    
    Args:
        text: Input text (CLO or Sub-CLO)
        
    Returns:
        Bloom label string (e.g., 'C3', 'A2', 'P4')
    """
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)
        label_id = outputs.logits.argmax(dim=-1).item()

    # Use model's built-in id2label mapping
    return model.config.id2label[label_id]


def predict_alignment(clo: str, sub_clo: str) -> tuple[str, str, bool]:
    """
    Predict Bloom labels for CLO and Sub-CLO, then determine alignment.
    
    Args:
        clo: Course Learning Outcome text
        sub_clo: Sub-CLO text
        
    Returns:
        Tuple of (clo_label, sub_clo_label, is_aligned)
    """
    clo_label = predict_bloom_label(clo)
    sub_clo_label = predict_bloom_label(sub_clo)
    aligned = is_aligned(clo_label, sub_clo_label)
    
    return clo_label, sub_clo_label, aligned