"""
Inference service for Fine-tuned IndoBERT (sequence classification).
Uses id2label.pkl from HF repo for label decoding (since config.json has generic labels).
"""

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from huggingface_hub import hf_hub_download
import torch
import pickle
from utils.constants import INDOBERT_CLASSIFIER_REPO
from services.alignment import is_aligned


# Load model and tokenizer once at module level
tokenizer = AutoTokenizer.from_pretrained(INDOBERT_CLASSIFIER_REPO)
model = AutoModelForSequenceClassification.from_pretrained(INDOBERT_CLASSIFIER_REPO)
model.eval()

# Load the actual id2label mapping from the Label-Encoder-Decoder folder
id2label_path = hf_hub_download(
    repo_id=INDOBERT_CLASSIFIER_REPO,
    filename="Label Encoder-Decoder/id2label.pkl"
)
with open(id2label_path, "rb") as f:
    id2label = pickle.load(f)


def predict_bloom_label(text: str) -> str:
    """
    Predict Bloom label for a single text input.
    Uses id2label.pkl from HF repo for decoding.
    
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

    # Use the loaded id2label mapping from pickle file
    return id2label[label_id]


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