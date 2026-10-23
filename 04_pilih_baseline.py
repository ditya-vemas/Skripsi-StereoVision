"""
Script: 04_pilih_baseline.py
Function: Validates selected baseline against AUV max width constraint and prepares test folders.
"""
import os
import importlib
config = importlib.import_module("01_config")

def select_and_validate_baselines():
    print("=" * 60)
    print("  VALIDASI DAN PENETAPAN BASELINE AUV")
    print("=" * 60)

    print(f"Lebar AUV Max      : {config.AUV_WIDTH_CM} cm")
    print(f"Syarat Baseline Max: <= {config.MAX_BASELINE_CM} cm")

    valid_baselines = {}
    for b_name, b_cm in config.BASELINES_CM.items():
        status = "VALID" if b_cm <= config.MAX_BASELINE_CM else "INVALID (Melebihi Batas)"
        print(f" - Baseline {b_name} ({b_cm} cm): {status}")
        if b_cm <= config.MAX_BASELINE_CM:
            valid_baselines[b_name] = b_cm

    if len(valid_baselines) != len(config.BASELINES_CM):
        print("[WARNING] Ada baseline yang melebihi batas maksimum AUV!")
    else:
        print("[SUCCESS] Semua baseline memenuhi syarat AUV.")

    config.setup_directories()
    print("[INFO] Rentang Uji Final Siap Digunakan untuk Pengambilan Data.")

if __name__ == "__main__":
    select_and_validate_baselines()
