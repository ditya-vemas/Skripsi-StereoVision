"""
Script: capture_checkerboard_single.py
Fungsi: Pengambilan dataset gambar Checkerboard untuk Kalibrasi Single Kamera.
"""
import cv2
import numpy as np
import os
import sys
import importlib

config = importlib.import_module("01_config")

def capture_checkerboard_single(cam_id=2):
    save_dir = os.path.join(config.DATASET_DIR, "single_cam", "checkerboard")
    os.makedirs(save_dir, exist_ok=True)

    cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    if not cap.isOpened():
        print(f"[ERROR] Kamera index {cam_id} tidak dapat dibuka.")
        return

    # Optimasi Bebas Lag (MJPEG & Buffer 1)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    pattern_size = config.CHECKERBOARD_INTERNAL_CORNERS  # (7, 5)
    count = len([f for f in os.listdir(save_dir) if f.endswith(".png")])

    print(f"[INFO] Pengambilan data Checkerboard Single Kamera (ID: {cam_id}).")
    print("[INFO] Tekan 'SPACE' atau 's' untuk simpan foto. Tekan 'q' untuk keluar.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Gagal membaca frame dari kamera.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, pattern_size, None)

        vis_frame = frame.copy()
        cv2.drawChessboardCorners(vis_frame, pattern_size, corners, found)

        status_color = (0, 255, 0) if found else (0, 0, 255)
        status_text = "READY TO CAPTURE" if found else "SEARCHING CORNERS..."

        cv2.putText(vis_frame, f"Saved: {count} | {status_text}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

        cv2.imshow(f"Capture Checkerboard Single (Cam {cam_id})", vis_frame)

        key = cv2.waitKey(1) & 0xFF
        if key in [ord('s'), 32]:  # Spacebar atau tombol 's'
            if found:
                fn = os.path.join(save_dir, f"img_{count:02d}.png")
                cv2.imwrite(fn, frame)
                print(f"[SAVED] Gambar tersimpan -> {fn}")
                count += 1
            else:
                print("[WARNING] Papan Checkerboard tidak terdeteksi sempurna!")
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    cam_id = int(sys.argv[1]) if len(sys.argv) > 1 else config.CAM_LEFT_ID
    capture_checkerboard_single(cam_id)