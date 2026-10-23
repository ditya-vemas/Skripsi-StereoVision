"""
Script: 10_rectify.py
Fungsi: Rektifikasi Stereo Real-Time dan Visualisasi Garis Epipolar.
Penggunaan: python 10_rectify.py [b10|b20|b30] [checkerboard|charuco]

python 10_rectify.py b10 checkerboard
python 10_rectify.py b20 checkerboard
python 10_rectify.py b30 checkerboard
python 10_rectify.py b10 charuco
python 10_rectify.py b20 charuco
python 10_rectify.py b30 charuco
"""
import cv2
import numpy as np
import os
import sys
import importlib

config = importlib.import_module("01_config")

def rectify_stream(baseline_key="b10", method="checkerboard"):
    # 1. Muat File Kalibrasi .npz
    npz_filename = f"calib_{method}_{baseline_key}.npz"
    npz_path = os.path.join(config.RESULTS_DIR, npz_filename)

    if not os.path.exists(npz_path):
        print(f"[ERROR] File kalibrasi tidak ditemukan: {npz_path}")
        print(f"[HINT] Jalankan kalibrasi stereo terlebih dahulu untuk {method} pada {baseline_key}.")
        return

    data = np.load(npz_path)
    K1, D1 = data['K1'], data['D1']
    K2, D2 = data['K2'], data['D2']
    R, T = data['R'], data['T']
    img_shape = tuple(data['img_shape'])  # (width, height)

    print(f"[INFO] Memuat kalibrasi: {npz_filename}")
    print(f"[INFO] Frame Resolution: {img_shape[0]}x{img_shape[1]}")

    # 2. Hitung Matriks Rektifikasi Stereo
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, img_shape, R, T,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0
    )

    # 3. Buat Undistort/Rectify Maps
    map1_l, map2_l = cv2.initUndistortRectifyMap(K1, D1, R1, P1, img_shape, cv2.CV_32FC1)
    map1_r, map2_r = cv2.initUndistortRectifyMap(K2, D2, R2, P2, img_shape, cv2.CV_32FC1)

    # 4. Inisialisasi Stream Kamera
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_V4L2
    cap_l = cv2.VideoCapture(config.CAM_LEFT_ID, backend)
    cap_r = cv2.VideoCapture(config.CAM_RIGHT_ID, backend)

    for cap in [cap_l, cap_r]:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap_l.isOpened() or not cap_r.isOpened():
        print("[ERROR] Gagal membuka kamera stereo.")
        return

    print(f"[INFO] Menjalankan Live Rectification [{method.upper()} | {baseline_key}]...")
    print("[INFO] Tekan 'q' untuk keluar.")

    while True:
        ret_l, frame_l = cap_l.read()
        ret_r, frame_r = cap_r.read()

        if not ret_l or not ret_r:
            print("[ERROR] Gagal membaca frame dari kamera.")
            break

        # Remap Gambar (Rektifikasi)
        rect_l = cv2.remap(frame_l, map1_l, map2_l, cv2.INTER_LINEAR)
        rect_r = cv2.remap(frame_r, map1_r, map2_r, cv2.INTER_LINEAR)

        # Gabungkan Frame Kiri dan Kanan secara Horizontal
        combined = np.hstack((rect_l, rect_r))

        # Gambar Garis Horisontal Epipolar (Kuning) Setiap 30 Piksel
        for y in range(0, combined.shape[0], 30):
            cv2.line(combined, (0, y), (combined.shape[1], y), (0, 255, 255), 1)

        cv2.putText(combined, f"RECTIFIED ({method.upper()} - {baseline_key})", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Stereo Rectification Test (Horizontal Lines)", combined)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap_l.release()
    cap_r.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    b_key = sys.argv[1] if len(sys.argv) > 1 else "b10"
    calib_method = sys.argv[2] if len(sys.argv) > 2 else "checkerboard"
    rectify_stream(b_key, calib_method)