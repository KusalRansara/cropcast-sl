"""
crop_config.py
--------------
Central config for all supported crops.
When you have Tea/Rubber/Coconut data, place files in:
    data/raw/tea/       data/raw/rubber/       data/raw/coconut/

Then update the config below with the file names for each crop.
The rest of the pipeline (preprocess, train, app) picks it up automatically.
"""

# ── Crop definitions ─────────────────────────────────────────────────────────
CROPS = {
    "paddy": {
        "label":       "Paddy (Rice)",
        "emoji":       "🌾",
        "color":       "#2e7d32",
        "seasons":     ["Maha", "Yala"],
        "unit_yield":  "kg/ha",
        "unit_prod":   "MT",
        "unit_extent": "ha",
        "files": {
            "yield_maha":   "data/raw/paddy/Average_Yeild-Maha_Season-1979-2024.xlsx",
            "yield_yala":   "data/raw/paddy/Average_Yeild-Yala_Season-1979-2024.xlsx",
            "prod_maha":    "data/raw/paddy/Production-Maha_Season-1979-2024.xlsx",
            "prod_yala":    "data/raw/paddy/Production-Yala_Season-1979-2024.xlsx",
            "extent_maha":  "data/raw/paddy/Harvested_Extent-Maha_Seasons-1979-2024.xlsx",
            "extent_yala":  "data/raw/paddy/Harvested_Extent-Yala_Seasons-1979-2024.xlsx",
        },
        "format": "paddy",   # parser type
    },

    "tea": {
        "label":       "Tea",
        "emoji":       "🍵",
        "color":       "#1b5e20",
        "seasons":     ["Annual"],   # Tea is harvested year-round
        "unit_yield":  "kg/ha",
        "unit_prod":   "MT",
        "unit_extent": "ha",
        "files": {
            # Upload your tea Excel files to data/raw/tea/ and set paths:
            # "yield":  "data/raw/tea/Tea_Yield_Districts_XXXX-XXXX.xlsx",
            # "prod":   "data/raw/tea/Tea_Production_Districts_XXXX-XXXX.xlsx",
            # "extent": "data/raw/tea/Tea_Extent_Districts_XXXX-XXXX.xlsx",
        },
        "format": "generic",
    },

    "rubber": {
        "label":       "Rubber",
        "emoji":       "🌳",
        "color":       "#bf360c",
        "seasons":     ["Annual"],
        "unit_yield":  "kg/ha",
        "unit_prod":   "MT",
        "unit_extent": "ha",
        "files": {
            # "yield":  "data/raw/rubber/Rubber_Yield_XXXX-XXXX.xlsx",
            # "prod":   "data/raw/rubber/Rubber_Production_XXXX-XXXX.xlsx",
            # "extent": "data/raw/rubber/Rubber_Extent_XXXX-XXXX.xlsx",
        },
        "format": "generic",
    },

    "coconut": {
        "label":       "Coconut",
        "emoji":       "🥥",
        "color":       "#e65100",
        "seasons":     ["Annual"],
        "unit_yield":  "k-nuts/ha",
        "unit_prod":   "M Nuts",
        "unit_extent": "ha",
        "files": {
            # "yield":  "data/raw/coconut/Coconut_Yield_XXXX-XXXX.xlsx",
            # "prod":   "data/raw/coconut/Coconut_Production_XXXX-XXXX.xlsx",
            # "extent": "data/raw/coconut/Coconut_Extent_XXXX-XXXX.xlsx",
        },
        "format": "generic",
    },
}

def get_available_crops():
    """Returns crops that have data files configured."""
    return {k: v for k, v in CROPS.items()
            if v.get("status") != "awaiting_data" and v.get("files")}

def get_all_crops():
    return CROPS

