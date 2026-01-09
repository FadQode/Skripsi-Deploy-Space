"""
Reusable UI components for the Gradio interface.
"""

import gradio as gr


def create_input_fields() -> tuple[gr.Textbox, gr.Textbox]:
    """
    Create the standard input fields for CLO and Sub-CLO.
    
    Returns:
        Tuple of (clo_textbox, sub_clo_textbox)
    """
    clo_input = gr.Textbox(
        label="CLO (Course Learning Outcome)",
        placeholder="Masukkan teks CLO...",
        lines=3
    )
    sub_clo_input = gr.Textbox(
        label="Sub-CLO",
        placeholder="Masukkan teks Sub-CLO...",
        lines=3
    )
    return clo_input, sub_clo_input


def create_bloom_outputs() -> tuple[gr.Textbox, gr.Textbox, gr.Textbox]:
    """
    Create output fields for models that predict Bloom labels.
    
    Returns:
        Tuple of (clo_label_output, sub_clo_label_output, alignment_output)
    """
    clo_label = gr.Textbox(label="CLO Bloom Label", interactive=False)
    sub_clo_label = gr.Textbox(label="Sub-CLO Bloom Label", interactive=False)
    alignment = gr.Textbox(label="Alignment Result", interactive=False)
    return clo_label, sub_clo_label, alignment


def create_alignment_output() -> gr.Textbox:
    """
    Create output field for Siamese model (direct alignment prediction).
    
    Returns:
        Alignment output textbox
    """
    return gr.Textbox(label="Alignment Result", interactive=False)


def format_bloom_result(clo_label: str, sub_clo_label: str, is_aligned: bool) -> tuple[str, str, str]:
    """
    Format the results for Bloom-based models.
    
    Args:
        clo_label: Predicted Bloom label for CLO
        sub_clo_label: Predicted Bloom label for Sub-CLO
        is_aligned: Whether the labels are aligned
        
    Returns:
        Tuple of formatted strings for display
    """
    alignment_text = "✅ Aligned" if is_aligned else "❌ Not Aligned"
    return clo_label, sub_clo_label, alignment_text


def format_siamese_result(is_aligned: bool) -> str:
    """
    Format the result for Siamese model.
    
    Args:
        is_aligned: Whether CLO and Sub-CLO are aligned
        
    Returns:
        Formatted string for display
    """
    return "✅ Aligned" if is_aligned else "❌ Not Aligned"