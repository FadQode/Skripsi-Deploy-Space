"""
Tab definitions for the Gradio interface.
Each tab corresponds to a different model.
"""

import gradio as gr
from ui.components import (
    create_input_fields,
    create_bloom_outputs,
    create_alignment_output,
    format_bloom_result,
    format_siamese_result
)
from services.inference_dl import predict_alignment as predict_dl_alignment
from services.inference_ml import predict_svm_alignment, predict_lgbm_alignment
from services.inference_siamese import predict_alignment as predict_siamese_alignment
from utils.constants import TAB_INDOBERT, TAB_SIAMESE, TAB_SVM, TAB_LGBM


def create_indobert_tab():
    """Create the Fine-tuned IndoBERT tab."""
    with gr.Tab(TAB_INDOBERT):
        gr.Markdown("### Fine-tuned IndoBERT Classifier")
        gr.Markdown("Predicts Bloom taxonomy labels for CLO and Sub-CLO, then determines alignment.")
        
        clo_input, sub_clo_input = create_input_fields()
        predict_btn = gr.Button("Predict", variant="primary")
        clo_output, sub_clo_output, alignment_output = create_bloom_outputs()
        
        def predict_and_format(clo: str, sub_clo: str):
            clo_label, sub_clo_label, is_aligned = predict_dl_alignment(clo, sub_clo)
            return format_bloom_result(clo_label, sub_clo_label, is_aligned)
        
        predict_btn.click(
            fn=predict_and_format,
            inputs=[clo_input, sub_clo_input],
            outputs=[clo_output, sub_clo_output, alignment_output]
        )


def create_siamese_tab():
    """Create the Siamese IndoBERT tab."""
    with gr.Tab(TAB_SIAMESE):
        gr.Markdown("### Siamese IndoBERT")
        gr.Markdown("Directly predicts alignment from CLO and Sub-CLO pair. No Bloom label prediction.")
        
        clo_input, sub_clo_input = create_input_fields()
        predict_btn = gr.Button("Predict", variant="primary")
        alignment_output = create_alignment_output()
        
        def predict_and_format(clo: str, sub_clo: str):
            is_aligned = predict_siamese_alignment(clo, sub_clo)
            return format_siamese_result(is_aligned)
        
        predict_btn.click(
            fn=predict_and_format,
            inputs=[clo_input, sub_clo_input],
            outputs=alignment_output
        )


def create_svm_tab():
    """Create the SVM tab."""
    with gr.Tab(TAB_SVM):
        gr.Markdown("### SVM Classifier")
        gr.Markdown("Predicts Bloom taxonomy labels for CLO and Sub-CLO, then determines alignment.")
        
        clo_input, sub_clo_input = create_input_fields()
        predict_btn = gr.Button("Predict", variant="primary")
        clo_output, sub_clo_output, alignment_output = create_bloom_outputs()
        
        def predict_and_format(clo: str, sub_clo: str):
            clo_label, sub_clo_label, is_aligned = predict_svm_alignment(clo, sub_clo)
            return format_bloom_result(clo_label, sub_clo_label, is_aligned)
        
        predict_btn.click(
            fn=predict_and_format,
            inputs=[clo_input, sub_clo_input],
            outputs=[clo_output, sub_clo_output, alignment_output]
        )


def create_lgbm_tab():
    """Create the LightGBM tab."""
    with gr.Tab(TAB_LGBM):
        gr.Markdown("### LightGBM Classifier")
        gr.Markdown("Predicts Bloom taxonomy labels for CLO and Sub-CLO, then determines alignment.")
        
        clo_input, sub_clo_input = create_input_fields()
        predict_btn = gr.Button("Predict", variant="primary")
        clo_output, sub_clo_output, alignment_output = create_bloom_outputs()
        
        def predict_and_format(clo: str, sub_clo: str):
            clo_label, sub_clo_label, is_aligned = predict_lgbm_alignment(clo, sub_clo)
            return format_bloom_result(clo_label, sub_clo_label, is_aligned)
        
        predict_btn.click(
            fn=predict_and_format,
            inputs=[clo_input, sub_clo_input],
            outputs=[clo_output, sub_clo_output, alignment_output]
        )


def create_all_tabs():
    """Create all tabs for the application."""
    create_indobert_tab()
    create_siamese_tab()
    create_svm_tab()
    create_lgbm_tab()