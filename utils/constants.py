"""
Constants for the Curriculum Alignment application.
Contains model paths and repository identifiers.
"""

# Hugging Face Model Repository IDs
from huggingface_hub import hf_hub_download



INDOBERT_BASE = "indobenchmark/indobert-base-p2"
INDOBERT_CLASSIFIER_REPO = "FadQ/Skripsi1-IndoberBase-Bloom-Classifier"
SIAMESE_INDOBERT_REPO = "FadQ/Skripsi2-indobertbase-alignmentclassifier-siamese"

# Local ML Model Paths

ML_REPO_ID = "FadQ/Skripis4-ML-Model"
SVM_MODEL_PATH = hf_hub_download(
    repo_id=ML_REPO_ID,
    filename="svm_bloom_level_tuned.pkl"
)

LGBM_MODEL_PATH = hf_hub_download(
    repo_id=ML_REPO_ID,
    filename="lgbm_bloom_multidomain.pkl"
)

LABEL_ENCODER_PATH = hf_hub_download(
    repo_id=ML_REPO_ID,
    filename="label_encoder_bloom.pkl"
)


# Tab Names
TAB_INDOBERT = "Fine-tuned IndoBERT"
TAB_SIAMESE = "Siamese IndoBERT"
TAB_SVM = "SVM"
TAB_LGBM = "LightGBM"
