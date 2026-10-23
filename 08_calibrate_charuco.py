"""
Script: 08_calibrate_charuco.py

python 08_calibrate_charuco.py b10
python 08_calibrate_charuco.py b20
python 08_calibrate_charuco.py b30

Function: Stereo Calibration using ChArUco Board.
"""
import cv2
import numpy as np
import glob
import os
import sys
import importlib

config = importlib.import_module("01_config")

def detect_charuco(gray, board, dictionary):
    """Fungsi deteksi kompatibel untuk semua versi OpenCV."""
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

def calibrate_charuco(baseline_key):
    img_dir = os.path.join(config.DATASET_DIR, baseline_key, "charuco")
    left_imgs = sorted(glob.glob(os.path.join(img_dir, "left_*.png")))
    right_imgs = sorted(glob.glob(os.path.join(img_dir, "right_*.png")))

    if len(left_imgs) == 0 or len(left_imgs) != len(right_imgs):
        print(f"[ERROR] Gambar ChArUco tidak ditemukan di {img_dir}")
        return

    dictionary = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICT_ID)
    board = cv2.aruco.CharucoBoard(
        (config.CHARUCO_SQUARES_X, config.CHARUCO_SQUARES_Y),
        config.CHARUCO_SQUARE_LENGTH_M,
        config.CHARUCO_MARKER_LENGTH_M,
        dictionary
    )

    all_corners_l, all_ids_l = [], []
    all_corners_r, all_ids_r = [], []
    all_obj_l, all_img_l = [], []
    all_obj_r, all_img_r = [], []
    img_shape = None

    print(f"[INFO] Memproses {len(left_imgs)} pasang gambar ChArUco ({baseline_key})...")

    for f_l, f_r in zip(left_imgs, right_imgs):
        img_l = cv2.imread(f_l)
        img_r = cv2.imread(f_r)
        gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
        if img_shape is None:
            img_shape = gray_l.shape[::-1]

        c_corners_l, c_ids_l = detect_charuco(gray_l, board, dictionary)
        c_corners_r, c_ids_r = detect_charuco(gray_r, board, dictionary)

        if c_ids_l is not None and c_ids_r is not None and len(c_ids_l) >= 4 and len(c_ids_r) >= 4:
            all_corners_l.append(c_corners_l)
            all_ids_l.append(c_ids_l)
            all_corners_r.append(c_corners_r)
            all_ids_r.append(c_ids_r)

            obj_pts_l, img_pts_l = board.matchImagePoints(c_corners_l, c_ids_l)
            obj_pts_r, img_pts_r = board.matchImagePoints(c_corners_r, c_ids_r)
            all_obj_l.append(obj_pts_l)
            all_img_l.append(img_pts_l)
            all_obj_r.append(obj_pts_r)
            all_img_r.append(img_pts_r)

    if len(all_corners_l) == 0:
        print("[ERROR] Tidak ada pasangan gambar dengan titik ChArUco valid di kedua kamera.")
        return

    print(f"[INFO] Terdeteksi pasangan valid: {len(all_corners_l)}")

    # Kalibrasi Single Camera
    if hasattr(cv2.aruco, 'calibrateCameraCharuco'):
        ret_l, K1, D1, _, _ = cv2.aruco.calibrateCameraCharuco(all_corners_l, all_ids_l, board, img_shape, None, None)
        ret_r, K2, D2, _, _ = cv2.aruco.calibrateCameraCharuco(all_corners_r, all_ids_r, board, img_shape, None, None)
    else:
        ret_l, K1, D1, _, _ = cv2.calibrateCamera(all_obj_l, all_img_l, img_shape, None, None)
        ret_r, K2, D2, _, _ = cv2.calibrateCamera(all_obj_r, all_img_r, img_shape, None, None)

    # Menyeleksi Titik Sudut Bersama (Common IDs) untuk Stereo Calibration
    objpoints, imgpts_l, imgpts_r = [], [], []
    cb_corners = board.getChessboardCorners()

    for i in range(len(all_ids_l)):
        ids_l = all_ids_l[i].flatten()
        ids_r = all_ids_r[i].flatten()
        common_ids = np.intersect1d(ids_l, ids_r)

        if len(common_ids) >= 4:
            pts_l, pts_r, pts_3d = [], [], []
            for cid in common_ids:
                idx_l = np.where(ids_l == cid)[0][0]
                idx_r = np.where(ids_r == cid)[0][0]

                pts_l.append(all_corners_l[i][idx_l])
                pts_r.append(all_corners_r[i][idx_r])
                pts_3d.append(cb_corners[cid])

            objpoints.append(np.array(pts_3d, dtype=np.float32))
            imgpts_l.append(np.array(pts_l, dtype=np.float32))
            imgpts_r.append(np.array(pts_r, dtype=np.float32))

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    ret_stereo, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        objpoints, imgpts_l, imgpts_r,
        K1, D1, K2, D2, img_shape,
        criteria=criteria, flags=cv2.CALIB_FIX_INTRINSIC
    )

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    out_file = os.path.join(config.RESULTS_DIR, f"calib_charuco_{baseline_key}.npz")
    np.savez(
        out_file,
        rms_single_l=ret_l, rms_single_r=ret_r, rms_stereo=ret_stereo,
        K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, E=E, F=F,
        img_shape=img_shape
    )

    print("=" * 60)
    print(f"HASIL KALIBRASI CHARUCO ({baseline_key}):")
    print(f" - RMS Single Left  : {ret_l:.4f} px")
    print(f" - RMS Single Right : {ret_r:.4f} px")
    print(f" - RMS Stereo Joint : {ret_stereo:.4f} px")
    print(f" - Estimasi Baseline: {np.linalg.norm(T)*100:.2f} cm (Fisik: {config.BASELINES_CM[baseline_key]} cm)")
    print(f" - Matriks Disimpan : {out_file}")
    print("=" * 60)

if __name__ == "__main__":
    b_key = sys.argv[1] if len(sys.argv) > 1 else "b10"
    calibrate_charuco(b_key)