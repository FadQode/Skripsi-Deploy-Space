## About This Application

This application provides inference for curriculum alignment between **Course Learning Outcomes (CLO)** and **Sub-CLO** using Bloom's Taxonomy classification.

### Available Models

| Model | Type | Description |
|-------|------|-------------|
| **Fine-tuned IndoBERT** | Deep Learning | Sequence classification model trained on Indonesian text |
| **Siamese IndoBERT** | Deep Learning | Directly predicts alignment from paired inputs |
| **SVM** | Machine Learning | Support Vector Machine classifier |
| **LightGBM** | Machine Learning | Gradient boosting classifier |

### Bloom's Taxonomy Domains

- **C** (Cognitive): Knowledge and intellectual skills
- **A** (Affective): Attitudes, values, and emotional responses  
- **P** (Psychomotor): Physical skills and motor abilities

### Alignment Rules

Two learning outcomes are considered **aligned** if:
1. They belong to the **same Bloom domain** (C, A, or P)
2. The Sub-CLO level is **less than or equal to** the CLO level