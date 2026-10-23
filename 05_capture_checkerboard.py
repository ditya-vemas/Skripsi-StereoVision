"""
Script: 05_capture_checkerboard.py

python 05_capture_checkerboard.py b10
python 05_capture_checkerboard.py b20
python 05_capture_checkerboard.py b30

Function: Synchronized dataset acquisition for Checkerboard calibration.
"""
import cv2
import numpy as np
import os
import sys
import importlib

config = importlib.import_module("01_config")

def capture_checkerboard(baseline_key):
    if baseline_key not in config.BASELINES_CM:
        print(f"[ERROR] Baseline key '{baseline_key}' tidak valid. Pilih dari {list(config.BASELINES_CM.keys())}")
        return

    save_dir = os.path.join(config.DATASET_DIR, baseline_key, "checkerboard")
    os.makedirs(save_dir, exist_ok=True)

    # Pilih backend sesuai sistem operasi
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_V4L2

    cap_l = cv2.VideoCapture(config.CAM_LEFT_ID, backend)
    cap_r = cv2.VideoCapture(config.CAM_RIGHT_ID, backend)

    for cap in [cap_l, cap_r]:
        # Force kompresi MJPEG untuk mencegah saturasi USB Bandwidth
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Membuang frame lama agar tidak delay

    pattern_size = config.CHECKERBOARD_INTERNAL_CORNERS
    count = len([f for f in os.listdir(save_dir) if f.startswith("left_")])

    # Flag deteksi cepat agar CPU tidak terbebani saat papan tidak terlihat
    flags_fast = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE

    print(f"[INFO] Pengambilan data Checkerboard untuk Baseline: {baseline_key} ({config.BASELINES_CM[baseline_key]} cm)")
    print("[INFO] Tekan 'SPACE' atau 's' untuk simpan pasangan gambar.")
    print("[INFO] Tekan 'q' untuk selesai.")

    while True:
        ret_l, frame_l = cap_l.read()
        ret_r, frame_r = cap_r.read()
        if not ret_l or not ret_r:
            print("[ERROR] Gagal membaca kamera.")
            break

        gray_l = cv2.cvtColor(frame_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(frame_r, cv2.COLOR_BGR2GRAY)

        # Deteksi titik sudut dengan akselerasi FAST_CHECK
        found_l, corners_l = cv2.findChessboardCorners(gray_l, pattern_size, flags_fast)
        found_r, corners_r = cv2.findChessboardCorners(gray_r, pattern_size, flags_fast)

        vis_l = frame_l.copy()
        vis_r = frame_r.copy()

        if found_l:
            cv2.drawChessboardCorners(vis_l, pattern_size, corners_l, found_l)
        if found_r:
            cv2.drawChessboardCorners(vis_r, pattern_size, corners_r, found_r)

        status_color = (0, 255, 0) if (found_l and found_r) else (0, 0, 255)
        status_text = "DETECTED (READY)" if (found_l and found_r) else "SEARCHING CORNERS..."

        cv2.putText(vis_l, f"Count: {count} | {status_text}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

        combined = np.hstack((vis_l, vis_r))
        cv2.imshow(f"Capture Checkerboard - {baseline_key}", combined)

        key = cv2.waitKey(1) & 0xFF
        if key in [ord('s'), 32]:
            if found_l and found_r:
                fn_l = os.path.join(save_dir, f"left_{count:02d}.png")
                fn_r = os.path.join(save_dir, f"right_{count:02d}.png")
                cv2.imwrite(fn_l, frame_l)
                cv2.imwrite(fn_r, frame_r)
                print(f"[SAVED] Pair {count:02d} -> {fn_l}")
                count += 1
            else:
                print("[WARNING] Board tidak terdeteksi di kedua kamera sekaligus!")
        elif key == ord('q'):
            break

    cap_l.release()
    cap_r.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    b_key = sys.argv[1] if len(sys.argv) > 1 else "b10"
    capture_checkerboard(b_key)