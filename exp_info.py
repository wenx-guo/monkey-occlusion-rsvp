"""Analysis-region names and their shared display/statistics order."""


def get_roi_map(monkey, roi, *, separate_v4=False):
    """Keep anatomical filenames separate from analysis labels."""
    if monkey not in ("M1", "M2"):
        raise ValueError("Unknown monkey: {}".format(monkey))
    if roi == "V4":
        return {"M1": "V4_1", "M2": "V4_2"}[monkey] if separate_v4 else "V4"
    if roi == "TEO":
        return {"M1": "TEO1", "M2": "TEO2"}[monkey]
    raise ValueError("Unknown ROI: {}".format(roi))


def get_roi_label(roi):
    """Format plot labels, including contrasts, without changing saved ROI IDs."""
    return roi.replace("V4_1", "V4 (M1)").replace("V4_2", "V4 (M2)")


# Pooled V4, followed by each monkey's TEO; derive labels from the mapping above.
ROI_ORDER = (
    get_roi_map("M1", "V4"),
    get_roi_map("M1", "TEO"),
    get_roi_map("M2", "TEO"),
)


ROI_VIEWS = (
    ("", ROI_ORDER),
    (
        "separate_v4",
        (
            get_roi_map("M1", "V4", separate_v4=True),
            get_roi_map("M2", "V4", separate_v4=True),
            *ROI_ORDER[1:],
        ),
    ),
    (
        "v4_only",
        (
            get_roi_map("M1", "V4", separate_v4=True),
            get_roi_map("M2", "V4", separate_v4=True),
        ),
    ),
)
