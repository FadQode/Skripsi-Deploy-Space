def is_aligned(clo_label: str, sub_label: str) -> bool:
    """
    Alignment rule:
    - Same Bloom domain (C / A / P)
    - Sub-CPMK level <= CPMK level
    """

    if not clo_label or not sub_label:
        return False

    # domain check
    if clo_label[0] != sub_label[0]:
        return False

    try:
        clo_level = int(clo_label[1:])
        sub_level = int(sub_label[1:])
    except ValueError:
        return False

    return sub_level <= clo_level