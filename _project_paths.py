from __future__ import annotations

import os
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = Path(os.environ.get("TFG_WORKSPACE_ROOT", SCRIPT_DIR.parent)).resolve()

DATA_ROOT = Path(os.environ.get("PEDAPATI_DATA_ROOT", WORKSPACE_ROOT / "pedapati_public_data")).resolve()
FEATURE_DIR = Path(os.environ.get("TFG_FEATURE_DIR", WORKSPACE_ROOT / "derived_features")).resolve()
OUTPUT_ROOT = Path(os.environ.get("TFG_OUTPUT_ROOT", WORKSPACE_ROOT / "FINALCODETFG_OUTPUTS")).resolve()
ML_OUTPUT_DIR = Path(
    os.environ.get(
        "TFG_ML_OUTPUT_DIR",
        WORKSPACE_ROOT / "06_final_machine_learning_outputs_clean_no_sbs",
    )
).resolve()

FINAL_DATA = FEATURE_DIR / "phaseeeg_pedapati_usable_features_all.csv"


def _contains_required_figshare_files(path: Path) -> bool:
    required = {
        "commbio_clinicalmeasures.csv",
        "Figure2e_SourceData.csv",
        "commbio_IAPF_src.csv",
        "commbio_AAC_68node.csv",
        "commbio_DkAtlasRegionRsnMni.csv",
    }
    return path.exists() and all((path / name).exists() for name in required)


def resolve_figshare_dir() -> Path:
    """Return the processed Pedapati Figshare package used by the final analyses."""
    env_path = os.environ.get("PEDAPATI_FIGSHARE_DIR")
    candidates = []
    if env_path:
        candidates.append(Path(env_path).resolve())
    candidates.extend(
        [
            DATA_ROOT / "19424015_v13",
            DATA_ROOT / "19424015",
            DATA_ROOT / "19424015 (1)",
            DATA_ROOT,
        ]
    )
    for candidate in candidates:
        if _contains_required_figshare_files(candidate):
            return candidate
    checked = "\n".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "The processed Pedapati Figshare package was not found. "
        "Run 00_download_pedapati_public_data.py first, or set PEDAPATI_FIGSHARE_DIR. "
        f"Checked:\n{checked}"
    )


PEDAPATI_DIR = resolve_figshare_dir()

FEATURE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
ML_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
