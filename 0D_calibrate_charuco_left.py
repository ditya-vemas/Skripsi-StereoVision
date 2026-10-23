"""
Script: 0D_calibrate_charuco_left.py
Fungsi: Kalibrasi ChArUco Kamera Kiri (Kompatibel OpenCV 4.7+)
"""
import cv2
import numpy as np
import glob
import os
import importlib

config = importlib.import_module("01_config")

def detect_charuco(gray, board, dictionary):
    if hasattr(cv2.aruco, 'CharucoDetector'):
        detector = cv2.aruco.CharucoDetector(board)
        c_corners, c_ids, _, _ = detector.detectBoard(gray)
        return c_corners, c_ids
    
    if hasattr(cv2.aruco, 'ArucoDetector'):
        detector = cv2.aruco.ArucoDetector(dictionary)
        m_corners, m_ids, _ = detector.detectMarkers(gray)
    else:
        m_corners, m_ids, _ = cv2.aruco.detectMarkers(gray, dictionary)

    if m_ids is not None and len(m_ids) > 0:
        _, c_corners, c_ids = cv2.aruco.interpolateCornersCharuco(m_corners, m_ids, gray, board)
        return c_corners, c_ids
    return None, None

def calibrate_charuco_left():
    img_dir = os.path.join(config.DATASET_DIR, "single_left", "charuco")
    images = sorted(glob.glob(os.path.join(img_dir, "*.png")))

    if len(images) == 0:
        print(f"[ERROR] Tidak ada gambar di: {img_dir}")
        return

    dictionary = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICT_ID)
    board = cv2.aruco.CharucoBoard(
        (config.CHARUCO_SQUARES_X, config.CHARUCO_SQUARES_Y),
        config.CHARUCO_SQUARE_LENGTH_M,
        config.CHARUCO_MARKER_LENGTH_M,
        dictionary
    )

    all_objpoints = []
    all_imgpoints = []
    img_shape = None

    print(f"[INFO] Memproses {len(images)} gambar ChArUco Kamera Kiri...")

    for fname in images:
        img = cv2.imread(fname)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img_shape is None:
            img_shape = gray.shape[::-1]

        c_corners, c_ids = detect_charuco(gray, board, dictionary)
        if c_ids is not None and len(c_ids) >= 4:
            # Dapatkan pasangan koordinat 3D (object) dan 2D (image)
            obj_pts, img_pts = board.matchImagePoints(c_corners, c_ids)
            all_objpoints.append(obj_pts)
            all_imgpoints.append(img_pts)

    if len(all_objpoints) == 0:
        print("[ERROR] Tidak cukup titik sudut ChArUco yang terdeteksi.")
        return

    print(f"[INFO] Jalankan kalibrasi menggunakan {len(all_objpoints)} frame valid...")
    
    # Gunakan calibrateCamera standar untuk kompatibilitas penuh OpenCV 4.7+
    if hasattr(cv2.aruco, 'calibrateCameraCharuco'):
        # Fallback ke API lama jika tersedia
        all_corners = [pts for pts in all_imgpoints]
        all_ids = [ids for ids in all_objpoints]
        rms, K, D, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
            all_corners, all_ids, board, img_shape, None, None
        )
    else:
        rms, K, D, rvecs, tvecs = cv2.calibrateCamera(
            all_objpoints, all_imgpoints, img_shape, None, None
        )

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    out_file = os.path.join(config.RESULTS_DIR, "calib_single_left_charuco.npz")
    np.savez(out_file, rms=rms, K=K, D=D, rvecs=rvecs, tvecs=tvecs, img_shape=img_shape)

    print("=" * 60)
    print("HASIL KALIBRASI KAMERA KIRI (CHARUCO):")
    print("=" * 60)
    print(f" - RMS Error : {rms:.4f} px")
    print(f" - fx, fy    : {K[0,0]:.2f}, {K[1,1]:.2f} px")
    print(f" - cx, cy    : {K[0,2]:.2f}, {K[1,2]:.2f}")
    print(f" - Saved to  : {out_file}")
    print("=" * 60)

if __name__ == "__main__":
    calibrate_charuco_left()