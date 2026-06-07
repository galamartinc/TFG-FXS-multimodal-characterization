from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
from pathlib import Path


FIGSHARE_ARTICLE_ID = "19424015"
FIGSHARE_API_URL = f"https://api.figshare.com/v2/articles/{FIGSHARE_ARTICLE_ID}"
ZENODO_RECORD_ID = "6385768"
ZENODO_API_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"
SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = Path(os.environ.get("TFG_WORKSPACE_ROOT", SCRIPT_DIR.parent)).resolve()
DATA_ROOT = Path(os.environ.get("PEDAPATI_DATA_ROOT", WORKSPACE_ROOT / "pedapati_public_data")).resolve()

REQUIRED_FIGSHARE_FILES = {
    "commbio_clinicalmeasures.csv",
    "Figure2e_SourceData.csv",
    "commbio_IAPF_src.csv",
    "commbio_AAC_68node.csv",
    "commbio_DkAtlasRegionRsnMni.csv",
    "commbio_GroupAssigments.csv",
    "commbio_preprocessingQA.csv",
    "commbio_IAPF_elec.csv",
    "commbio_DkAtlasVertices.csv",
    "commbio_ElecEgi128v2.csv",
    "commbio_bstSourcePow_RelPow865.csv",
    "commbio_bstSourcePow_MN_EEG_Constr_2018_sourceRelPow865.csv",
    "commbio_bstSourcePow_MN_EEG_Constr_2018_sourceAbsPow855.csv",
    "Figure2a_SourceData.csv",
    "Figure3a_SourceData.csv",
    "Figure3b_SourceData.csv",
    "Figure3c_Region_SourceData.csv",
    "Figure3c_Rsn_SourceData.csv",
    "Figure4a_Estimates_SourceData.csv",
    "Figure4a_SubjectLevel_SourceData.csv",
    "Figure4b_SourceData.csv",
    "Figure5c_model_SourceData.csv",
    "Figure5c_rsn__SourceData.csv",
}


def load_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path, expected_md5: str | None = None) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if expected_md5 is None or md5sum(destination) == expected_md5:
            print(f"Already available: {destination.name}")
            return
        destination.unlink()
    print(f"Downloading: {destination.name}")
    urllib.request.urlretrieve(url, destination)
    if expected_md5 and md5sum(destination) != expected_md5:
        raise ValueError(f"MD5 check failed for {destination}")


def download_figshare(all_files: bool) -> None:
    metadata = load_json(FIGSHARE_API_URL)
    out_dir = DATA_ROOT / "19424015_v13"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figshare_19424015_v13_manifest.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    files = metadata["files"]
    selected = files if all_files else [f for f in files if f["name"] in REQUIRED_FIGSHARE_FILES]
    missing = REQUIRED_FIGSHARE_FILES - {f["name"] for f in files}
    if missing:
        raise FileNotFoundError(f"Required Figshare files not found in metadata: {sorted(missing)}")
    for file_info in selected:
        download_file(
            file_info["download_url"],
            out_dir / file_info["name"],
            file_info.get("computed_md5") or file_info.get("supplied_md5"),
        )
    print(f"Figshare processed data ready at: {out_dir}")


def download_zenodo_raw(include_raw_eeg: bool) -> None:
    metadata = load_json(ZENODO_API_URL)
    out_dir = DATA_ROOT / "6385768_zenodo_raw_eeg"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "zenodo_6385768_manifest.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    if not include_raw_eeg:
        print(
            "Zenodo metadata saved. Raw .set/.fdt files were not downloaded because "
            "they are not used by the final Python analyses."
        )
        return
    for file_info in metadata["files"]:
        checksum = file_info.get("checksum", "")
        expected_md5 = checksum.split("md5:", 1)[1] if checksum.startswith("md5:") else None
        download_file(file_info["links"]["self"], out_dir / file_info["key"], expected_md5)
    print(f"Zenodo raw EEG data ready at: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download the public Pedapati et al. data needed to reproduce the TFG analyses."
    )
    parser.add_argument(
        "--all-figshare",
        action="store_true",
        help="Download all Figshare files instead of only the files needed by the final analyses.",
    )
    parser.add_argument(
        "--include-zenodo-raw-eeg",
        action="store_true",
        help="Also download the large Zenodo .set/.fdt EEG files. These are not used by the final analyses.",
    )
    args = parser.parse_args()
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    download_figshare(all_files=args.all_figshare)
    download_zenodo_raw(include_raw_eeg=args.include_zenodo_raw_eeg)


if __name__ == "__main__":
    main()
