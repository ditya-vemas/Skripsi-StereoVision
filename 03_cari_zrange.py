"""
Script: 03_cari_zrange.py
Function: Calculates theoretical f_px (in water) and Z_min, Z_max range for each baseline.
"""
import numpy as np
import json
import os
import importlib
config = importlib.import_module("01_config")

def calculate_zrange():
    print("=" * 60)
    print("  ESTIMASI RENTANG JARAK Z (Z-RANGE) DI DALAM AIR")
    print("=" * 60)

    fov_rad = np.radians(config.FOV_WATER_DEG)
    f_px = config.FRAME_WIDTH / (2.0 * np.tan(fov_rad / 2.0))

    print(f"Lebar Gambar (W)   : {config.FRAME_WIDTH} px")
    print(f"FOV di Udara       : {config.FOV_AIR_DEG:.2f}°")
    print(f"FOV Efektif Air    : {config.FOV_WATER_DEG:.2f}°")
    print(f"Focal Length (f_px): {f_px:.2f} px")

    disp_min = 1.0     # px
    disp_max = 128.0   # px

    zrange_data = {}
    print(f"{'Baseline':<10} | {'B (cm)':<8} | {'Z_min (cm)':<12} | {'Z_max (cm)':<12}")
    print("-" * 50)

    for b_name, b_cm in config.BASELINES_CM.items():
        z_min_cm = (f_px * b_cm) / disp_max
        z_max_cm = (f_px * b_cm) / disp_min

        zrange_data[b_name] = {
            "baseline_cm": b_cm,
            "f_px": round(f_px, 2),
            "z_min_cm": round(z_min_cm, 2),
            "z_max_cm": round(z_max_cm, 2)
        }
        print(f"{b_name:<10} | {b_cm:<8.1f} | {z_min_cm:<12.2f} | {z_max_cm:<12.2f}")

    print("-" * 50)
    
    out_path = os.path.join(config.RESULTS_DIR, "zrange_info.json")
    with open(out_path, "w") as f:
        json.dump(zrange_data, f, indent=4)

    print(f"[INFO] Hasil estimasi Z-range disimpan di: {out_path}")
    return f_px, zrange_data

if __name__ == "__main__":
    calculate_zrange()
