"""
Script: 02_cek_kamera.py
Fungsi: Cek feed kamera stereo (2 kamera) menggunakan metode referensi bebas lag.
"""
import cv2
import numpy as np
import os
import importlib

config = importlib.import_module("01_config")

def buka_kamera(index, label="Kamera"):
    # Gunakan backend bawaan OS tanpa memaksakan V4L2 spesifik
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    if not cap.isOpened():
        print(f"[GAGAL] {label} index {index} tidak terbaca.")
        return None

    # 1. Paksa format MJPG terlebih dahulu (kunci utama bebas delay)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    # 2. Atur resolusi
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    # 3. Minimalkan buffer internal agar frame selalu real-time
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # 4. Kunci kontrol manual kamera
    ok_af = cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    ok_ae = cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
    ok_awb = cap.set(cv2.CAP_PROP_AUTO_WB, 0)

    print(f"\n=== {label} (index {index}) ===")
    print(f"Resolusi aktual : {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    print(f"FPS aktual      : {cap.get(cv2.CAP_PROP_FPS)}")
    print(f"Autofocus lock  : {'berhasil' if ok_af else 'tidak didukung driver'}")
    print(f"Auto-exposure   : {'berhasil' if ok_ae else 'tidak didukung driver'}")

    return cap

def test_stereo_cameras():
    print("[INFO] Membuka kedua kamera stereo...")
    cap_l = buka_kamera(config.CAM_LEFT_ID, "Kamera Kiri")
    cap_r = buka_kamera(config.CAM_RIGHT_ID, "Kamera Kanan")

    if cap_l is None or cap_r is None:
        print("\n[ERROR] Gagal membuka salah satu atau kedua kamera. Periksa koneksi atau index pada 01_config.py.")
        if cap_l: cap_l.release()
        if cap_r: cap_r.release()
        return

    print("\nPreview Stereo Berjalan (Bebas Lag). Tekan 'q' untuk keluar.")

    while True:
        ret_l, frame_l = cap_l.read()
        ret_r, frame_r = cap_r.read()

        if not ret_l or not ret_r:
            print("[ERROR] Gagal membaca frame dari kamera.")
            break

        # Proteksi: Resize frame kanan jika resolusi fisik aktual kedua kamera berbeda
        if frame_l.shape != frame_r.shape:
            frame_r = cv2.resize(frame_r, (frame_l.shape[1], frame_l.shape[0]))

        # Overlay teks informasi
        cv2.putText(frame_l, f"Left ({frame_l.shape[1]}x{frame_l.shape[0]})", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame_r, f"Right ({frame_r.shape[1]}x{frame_r.shape[0]})", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Garis silang penyejajar (Crosshair)
        h, w, _ = frame_l.shape
        cv2.line(frame_l, (w//2 - 15, h//2), (w//2 + 15, h//2), (0, 255, 255), 1)
        cv2.line(frame_l, (w//2, h//2 - 15), (w//2, h//2 + 15), (0, 255, 255), 1)
        cv2.line(frame_r, (w//2 - 15, h//2), (w//2 + 15, h//2), (0, 255, 255), 1)
        cv2.line(frame_r, (w//2, h//2 - 15), (w//2, h//2 + 15), (0, 255, 255), 1)

        # Penggabungan gambar secara horizontal
        combined = np.hstack((frame_l, frame_r))

        # Pengecilan otomatis ukuran jendela tampilan agar tidak melebihi lebar layar
        display_scale = 0.5 if frame_l.shape[1] >= 1280 else 0.8
        disp_w = int(combined.shape[1] * display_scale)
        disp_h = int(combined.shape[0] * display_scale)
        combined_disp = cv2.resize(combined, (disp_w, disp_h))

        cv2.imshow("Stereo Camera Feed (No-Delay Test)", combined_disp)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap_l.release()
    cap_r.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_stereo_cameras()