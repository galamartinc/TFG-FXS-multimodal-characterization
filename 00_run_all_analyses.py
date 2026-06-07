from __future__ import annotations

from pathlib import Path
import subprocess
import sys


SCRIPT_DIR = Path(__file__).resolve().parent


ANALYSIS_STEPS = [
    ("00_download_pedapati_public_data.py", []),
    ("01_data_preparation_and_feature_table.py", []),
    ("02_data_availability_and_missingness.py", []),
    ("03_normality_analysis.py", []),
    ("04_double_bump_analysis.py", []),
    ("05_group_comparisons_fxs_vs_tdc.py", []),
    ("06_group_comparisons_sex.py", []),
    ("07_clinical_correlation_analysis.py", []),
    ("08_eeg_clinical_correlation_analysis.py", []),
    ("09_machine_learning_main_analysis.py", ["--mode", "baseline"]),
    ("10_subdomain_prediction_analysis.py", []),
    ("11_yeo_johnson_transformation_analysis.py", []),
    ("12_machine_learning_after_yeo_johnson.py", ["--mode", "yeo-johnson"]),
]


def main() -> None:
    for script_name, args in ANALYSIS_STEPS:
        script_path = SCRIPT_DIR / script_name
        if not script_path.exists():
            raise FileNotFoundError(f"Missing analysis script: {script_path}")
        command = [sys.executable, str(script_path), *args]
        print(f"\nRunning {script_name} {' '.join(args)}")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
