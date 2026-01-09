"""
Inference services for traditional ML models (SVM and LightGBM).
- SVM outputs string labels directly (no decoding needed)
- LightGBM outputs numeric labels (uses label encoder for decoding)
"""

import joblib
from utils.constants import SVM_MODEL_PATH, LGBM_MODEL_PATH, LABEL_ENCODER_PATH
from utils.label_mapper import decode_label
from services.alignment import is_aligned


# Load models once at module level
svm_model = joblib.load(SVM_MODEL_PATH)
lgbm_model = joblib.load(LGBM_MODEL_PATH)
label_encoder = joblib.load(LABEL_ENCODER_PATH)


# ============== SVM Inference ==============

def predict_svm_label(text: str) -> str:
    """
    Predict Bloom label using SVM model.
    SVM was trained with string labels, so output is already decoded.
    
    Args:
        text: Input text (CLO or Sub-CLO)
        
    Returns:
        Bloom label string (e.g., 'C3', 'A2', 'P4')
    """
    # SVM outputs string labels directly
    return svm_model.predict([text])[0]


def predict_svm_alignment(clo: str, sub_clo: str) -> tuple[str, str, bool]:
    """
    Predict Bloom labels for CLO and Sub-CLO using SVM, then determine alignment.
    
    Args:
        clo: Course Learning Outcome text
        sub_clo: Sub-CLO text
        
    Returns:
        Tuple of (clo_label, sub_clo_label, is_aligned)
    """
    clo_label = predict_svm_label(clo)
    sub_clo_label = predict_svm_label(sub_clo)
    aligned = is_aligned(clo_label, sub_clo_label)
    
    return clo_label, sub_clo_label, aligned


# ============== LightGBM Inference ==============

def predict_lgbm_label(text: str) -> str:
    """
    Predict Bloom label using LightGBM model.
    LightGBM outputs numeric labels, requires label encoder for decoding.
    
    Args:
        text: Input text (CLO or Sub-CLO)
        
    Returns:
        Bloom label string (e.g., 'C3', 'A2', 'P4')
    """
    # LightGBM outputs numeric labels
    encoded_label = lgbm_model.predict([text])[0]
    return decode_label(label_encoder, int(encoded_label))


def predict_lgbm_alignment(clo: str, sub_clo: str) -> tuple[str, str, bool]:
    """
    Predict Bloom labels for CLO and Sub-CLO using LightGBM, then determine alignment.
    
    Args:
        clo: Course Learning Outcome text
        sub_clo: Sub-CLO text
        
    Returns:
        Tuple of (clo_label, sub_clo_label, is_aligned)
    """
    clo_label = predict_lgbm_label(clo)
    sub_clo_label = predict_lgbm_label(sub_clo)
    aligned = is_aligned(clo_label, sub_clo_label)
    
    return clo_label, sub_clo_label, aligned