"""Verified experimental condition identities, presence rules and RDM permutations."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform

IDENTITIES = [
    "bowl",
    "mug",
    "banana",
    "watermelon",
    "monkey_hand",
    "human_hand",
    "monkey_face",
    "human_face",
]
CATEGORY_MAP = {
    "human_face": "face",
    "human_hand": "hands",
    "monkey_face": "macaque_face",
    "monkey_hand": "macaque_hand",
}
SHORT_LABELS = [
    "bowl",
    "mug",
    "banana",
    "watermelon",
    "m hand",
    "h hand",
    "m face",
    "h face",
]


def load_conditions(path):
    import xarray as xr

    with xr.open_dataarray(path) as original:
        assert (
            set(original.dims) == {"front", "back"} and original.ndim == 2
        ), "category.nc must have named front and back dimensions"
        front = list(map(str, original.front.values))
        back = list(map(str, original.back.values))
        assert len(front) == len(back) == 8 and set(front) == set(back) == set(
            IDENTITIES
        ), "Expected the eight distinct experimental identities on each axis"
        array = original.load().transpose("front", "back")
        rows = []
        for f in front:
            for b in back:
                stimulus = str(array.sel(front=f, back=b).item())
                assert (
                    stimulus.isdigit()
                ), "Expected numeric BMP condition identifiers"
                isolated = f == b  # Equal identities mark isolated-object conditions.
                rows.append(
                    {
                        "stimulus": stimulus,
                        "front_identity": f,
                        "back_coordinate": b,
                        "back_identity": None if isolated else b,
                        "condition_type": "isolated" if isolated else "occluded",
                        "back_present": not isolated,
                        "front_category": CATEGORY_MAP.get(f, f),
                        "back_category": None if isolated else CATEGORY_MAP.get(b, b),
                    }
                )
    frame = pd.DataFrame(rows)
    assert (
        frame.stimulus.nunique() == 64
        and frame.condition_type.value_counts().to_dict()
        == {"occluded": 56, "isolated": 8}
    ), ("Expected 56 unique pairs and eight isolated conditions")
    return frame


def verify_taxonomy(categories):
    assert len(categories) == 82 and set(categories.values()) == set(
        range(82)
    ), "Expected an 82-class taxonomy with unique contiguous class indices"
    assert set(CATEGORY_MAP.get(x, x) for x in IDENTITIES) <= set(
        categories
    ), "Experimental category mapping is absent from the training taxonomy"


def condition_order(stims, conditions):
    assert (
        len(stims) == 64 and len(set(stims)) == 64
    ), "Expected 64 unique RDM conditions"
    assert set(map(str, stims)) == set(
        conditions.stimulus
    ), "Neural/model condition set differs from category.nc"
    d = conditions.copy()
    d["_front"] = d.front_identity.map(IDENTITIES.index)
    d["_isolated"] = d.condition_type.eq("isolated")
    d["_back"] = d.back_coordinate.map(IDENTITIES.index)
    d = d.sort_values(["_front", "_isolated", "_back"]).drop(
        columns=["_front", "_isolated", "_back"]
    )
    source_indices = {str(s): i for i, s in enumerate(stims)}
    d["source_index_zero_based"] = d.stimulus.map(source_indices)
    d["display_index_one_based"] = np.arange(1, 65)
    return d.reset_index(drop=True)


def permute_rdms(vectors, permutation):
    values = np.asarray(vectors)
    p = np.asarray(permutation, int)
    assert len(p) == 64 and np.array_equal(
        np.sort(p), np.arange(64)
    ), "RDM permutation must contain each condition once"
    assert values.shape[-1] == 2016, "Expected 64-condition condensed RDMs"
    flat = values.reshape(-1, 2016)
    out = np.stack(
        [squareform(squareform(v)[np.ix_(p, p)], checks=False) for v in flat]
    )
    return out.reshape(values.shape)
