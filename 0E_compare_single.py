"""
Script: 0E_eval_single_calib.py
Fungsi: Evaluasi dan Komparasi Hasil Kalibrasi Single Camera (Checkerboard vs ChArUco)
"""
import numpy as np
import os
import importlib

config = importlib.import_module("01_config")

def hitung_fov(fx, fy, width, height):
    fov_h = 2 * np.degrees(np.arctan(width / (2 * fx)))
    fov_v = 2 * np.degrees(np.arctan(height / (2 * fy)))
    return fov_h, fov_v

def evaluasi_file_calib(filepath):
    if not os.path.exists(filepath):
        return None

    data = np.load(filepath)
    rms = float(data['rms'])
    K = data['K']
    D = data['D'].ravel()
    img_shape = data['img_shape']  # (width, height)

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    w, h = img_shape[0], img_shape[1]

    aspect_ratio = fx / fy
    offset_cx = cx - (w / 2.0)
    offset_cy = cy - (h / 2.0)
    fov_h, fov_v = hitung_fov(fx, fy, w, h)

    return {
        "rms": rms,
        "fx": fx,
        "fy": fy,
        "aspect_ratio": aspect_ratio,
        "cx": cx,
        "cy": cy,
        "offset_cx": offset_cx,
        "offset_cy": offset_cy,
        "fov_h": fov_h,
        "fov_v": fov_v,
        "k1": D[0] if len(D) > 0 else 0.0,
        "k2": D[1] if len(D) > 1 else 0.0
    }

def main():
    targets = {
        "LEFT - Checkerboard" : "calib_single_left_checkerboard.npz",
        "LEFT - ChArUco"      : "calib_single_left_charuco.npz",
        "RIGHT - Checkerboard": "calib_single_right_checkerboard.npz",
        "RIGHT - ChArUco"     : "calib_single_right_charuco.npz",
    }

    print("=" * 95)
    print(f"{'LABEL KALIBRASI':<22} | {'RMS (px)':<8} | {'fx':<7} | {'fy':<7} | {'fx/fy':<6} | {'cx':<6} | {'cy':<6} | {'FOV (H x V)'}")
    print("=" * 95)

    terdapat_data = False
    for label, filename in targets.items():
        filepath = os.path.join(config.RESULTS_DIR, filename)
        res = evaluasi_file_calib(filepath)

        if res is None:
            print(f"{label:<22} | File tidak ditemukan ({filename})")
            continue

        terdapat_data = True
        fov_str = f"{res['fov_h']:.1f}° x {res['fov_v']:.1f}°"
        print(f"{label:<22} | {res['rms']:<8.4f} | {res['fx']:<7.1f} | {res['fy']:<7.1f} | {res['aspect_ratio']:<6.3f} | {res['cx']:<6.1f} | {res['cy']:<6.1f} | {fov_str}")

    print("=" * 95)

    if terdapat_data:
        print("\n** CATATAN EVALUASI **")
        print("1. RMS Error        : Nilai < 0.5 px tergolong presisi tinggi, < 1.0 px cukup baik.")
        print("2. Rasio fx/fy      : Nilai ideal mendekati 1.000 (menandakan bentuk piksel persegi sempurna).")
        print("3. Principal Point : Titik (cx, cy) ideal mendekati pusat frame (320, 240 untuk resolusi 640x480).")

if __name__ == "__main__":
    main()