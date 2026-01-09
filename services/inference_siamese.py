"""
Inference service for Siamese IndoBERT.
Directly predicts alignment from paired CLO and Sub-CLO inputs.
No Bloom label prediction is performed.

Note: HF repo only contains weights, so architecture is defined here.
"""

from transformers import AutoTokenizer, AutoModel
from huggingface_hub import hf_hub_download
import torch
import torch.nn as nn
from utils.constants import SIAMESE_INDOBERT_REPO


# ============== Model Architecture ==============

class SiameseIndoBert(nn.Module):
    """
    Siamese network using IndoBERT as the encoder.
    Takes two text inputs and predicts binary alignment.
    """
    def __init__(self, model_name: str, dropout: float = 0.1, hidden_dropout: float = 0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            model_name,
            use_safetensors=True,
            output_hidden_states=False
        )
        hs = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        # Classifier: takes concatenation [hA, hB, |hA-hB|, hA*hB]
        self.classifier = nn.Sequential(
            nn.Linear(hs * 4, hs),
            nn.ReLU(),
            nn.Dropout(hidden_dropout),
            nn.Linear(hs, 1)  # output logits for binary classification
        )

    def encode(self, input_ids, attention_mask):
        """Return pooled CLS embedding."""
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            pooled = out.pooler_output
        elif hasattr(out, "last_hidden_state"):
            pooled = out.last_hidden_state[:, 0, :]
        else:
            # Fallback: hidden_states[-1][:,0,:] if available
            if hasattr(out, "hidden_states") and out.hidden_states:
                pooled = out.hidden_states[-1][:, 0, :]
            else:
                raise ValueError("Encoder output has no pooler_output/last_hidden_state/hidden_states")
        return pooled

    def forward(self, input_ids_a, attention_mask_a, input_ids_b, attention_mask_b):
        """
        Forward pass for Siamese network.
        
        Args:
            input_ids_a: Token IDs for text A (CLO)
            attention_mask_a: Attention mask for text A
            input_ids_b: Token IDs for text B (Sub-CLO)
            attention_mask_b: Attention mask for text B
            
        Returns:
            Logits for binary classification (bs,)
        """
        hA = self.encode(input_ids_a, attention_mask_a)  # (bs, hs)
        hB = self.encode(input_ids_b, attention_mask_b)
        diff = torch.abs(hA - hB)
        mul = hA * hB
        feat = torch.cat([hA, hB, diff, mul], dim=-1)
        feat = self.dropout(feat)
        logits = self.classifier(feat).squeeze(-1)  # (bs,)
        return logits


# ============== Load Model ==============

# Base encoder model name (IndoBERT)
BASE_ENCODER = "indobenchmark/indobert-base-p2"

# Load tokenizer from base model
# tokenizer dari base model
tokenizer = AutoTokenizer.from_pretrained(BASE_ENCODER)

# encoder dari repo siamese (weights fine-tuned)
encoder = AutoModel.from_pretrained(
    SIAMESE_INDOBERT_REPO,
    use_safetensors=True
)

# bangun arsitektur siamese
model = SiameseIndoBert(encoder)

# load classifier weights (pt)
classifier_path = hf_hub_download(
    repo_id=SIAMESE_INDOBERT_REPO,
    filename="classifier.pt"
)

classifier_state = torch.load(
    classifier_path,
    map_location="cpu",
    weights_only=False
)

model.classifier.load_state_dict(classifier_state)
model.eval()

# ============== Inference ==============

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
    # Tokenize both inputs separately
    inputs_a = tokenizer(
        clo,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )
    inputs_b = tokenizer(
        sub_clo,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        logits = model(
            input_ids_a=inputs_a["input_ids"],
            attention_mask_a=inputs_a["attention_mask"],
            input_ids_b=inputs_b["input_ids"],
            attention_mask_b=inputs_b["attention_mask"]
        )
        # Binary classification: sigmoid > 0.5 means aligned
        prediction = torch.sigmoid(logits).item() > 0.5

    return prediction