"""
Inference service for Siamese IndoBERT.
Directly predicts alignment from paired CLO and Sub-CLO inputs.
No Bloom label prediction is performed.
"""

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from utils.constants import SIAMESE_INDOBERT_REPO, INDOBERT_BASE


# Load model and tokenizer once at module level
tokenizer = AutoTokenizer.from_pretrained(INDOBERT_BASE)
model = AutoModelForSequenceClassification.from_pretrained(SIAMESE_INDOBERT_REPO)
model.eval()


def predict_alignment(clo: str, sub_clo: str) -> bool:
    """
    Predict alignment directly from CLO and Sub-CLO pair.
    Siamese model takes both inputs and predicts if they are aligned.
    
    Args:
        clo: Course Learning Outcome text
        sub_clo: Sub-CLO text
        
    Returns:
        Boolean indicating whether CLO and Sub-CLO are aligned
    """
    # Tokenize as a sentence pair
    inputs = tokenizer(
        clo,
        sub_clo,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)
        prediction = outputs.logits.argmax(dim=-1).item()

    # Use model's id2label if available for clarity
    if hasattr(model.config, 'id2label'):
        label = model.config.id2label[prediction]
        # Handle various label formats
        return label.lower() in ['aligned', 'true', '1', 'yes']
    
    return bool(prediction)