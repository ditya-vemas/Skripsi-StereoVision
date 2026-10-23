"""
Script: 10_compare_calibration.py
Function: Compares RMS error, focal lengths, baseline distance errors between Checkerboard and ChArUco.
"""
import numpy as np
import os
import csv
import importlib
config = importlib.import_module("01_config")

def compare_calibrations():
    print("=" * 80)
    print(f"{'Baseline':<8} | {'Method':<12} | {'RMS Stereo (px)':<16} | {'fx_Left (px)':<12} | {'Baseline Calc (cm)':<18} | {'Error B (cm)':<10}")
    print("=" * 80)

    records = []

    for b_key, b_phys_cm in config.BASELINES_CM.items():
        cb_path = os.path.join(config.RESULTS_DIR, f"calib_checkerboard_{b_key}.npz")
        ch_path = os.path.join(config.RESULTS_DIR, f"calib_charuco_{b_key}.npz")

        for method, pth in [("Checkerboard", cb_path), ("ChArUco", ch_path)]:
            if os.path.exists(pth):
                data = np.load(pth)
                rms = float(data['rms_stereo'])
                fx_l = float(data['K1'][0, 0])
                b_calc_cm = float(np.linalg.norm(data['T']) * 100.0)
                err_b_cm = abs(b_calc_cm - b_phys_cm)

                print(f"{b_key:<8} | {method:<12} | {rms:<16.4f} | {fx_l:<12.2f} | {b_calc_cm:<18.2f} | {err_b_cm:<10.2f}")

                records.append({
                    "baseline": b_key,
                    "physical_b_cm": b_phys_cm,
                    "method": method,
                    "rms_stereo_px": rms,
                    "fx_left_px": fx_l,
                    "calculated_b_cm": b_calc_cm,
                    "error_b_cm": err_b_cm
                })
            else:
                print(f"{b_key:<8} | {method:<12} | {'FILE NOT FOUND':<16} | {'-':<12} | {'-':<18} | {'-':<10}")

    print("=" * 80)

    csv_out = os.path.join(config.RESULTS_DIR, "calibration_comparison_summary.csv")
    if records:
        with open(csv_out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
        print(f"[INFO] Ringkasan perbandingan kalibrasi disimpan di: {csv_out}")

if __name__ == "__main__":
    compare_calibrations()
