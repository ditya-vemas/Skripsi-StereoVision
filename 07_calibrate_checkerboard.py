"""
Script: 07_calibrate_checkerboard.py

python 07_calibrate_checkerboard.py b10
python 07_calibrate_checkerboard.py b20
python 07_calibrate_checkerboard.py b30

Function: Stereo Calibration using Checkerboard.
"""
import cv2
import numpy as np
import glob
import os
import sys
import importlib
config = importlib.import_module("01_config")

def calibrate_checkerboard(baseline_key):
    img_dir = os.path.join(config.DATASET_DIR, baseline_key, "checkerboard")
    left_imgs = sorted(glob.glob(os.path.join(img_dir, "left_*.png")))
    right_imgs = sorted(glob.glob(os.path.join(img_dir, "right_*.png")))

    if len(left_imgs) == 0 or len(left_imgs) != len(right_imgs):
        print(f"[ERROR] Jumlah gambar tidak valid di {img_dir}")
        return

    pattern_size = config.CHECKERBOARD_INTERNAL_CORNERS
    sq_size = config.CHECKERBOARD_SQUARE_SIZE_M

    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2) * sq_size

    objpoints = []
    imgpoints_l = []
    imgpoints_r = []

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    img_shape = None

    print(f"[INFO] Memproses {len(left_imgs)} pasang gambar Checkerboard ({baseline_key})...")

    for f_l, f_r in zip(left_imgs, right_imgs):
        img_l = cv2.imread(f_l)
        img_r = cv2.imread(f_r)
        gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
        if img_shape is None:
            img_shape = gray_l.shape[::-1]

        found_l, corners_l = cv2.findChessboardCorners(gray_l, pattern_size, None)
        found_r, corners_r = cv2.findChessboardCorners(gray_r, pattern_size, None)

        if found_l and found_r:
            corners_l2 = cv2.cornerSubPix(gray_l, corners_l, (11, 11), (-1, -1), criteria)
            corners_r2 = cv2.cornerSubPix(gray_r, corners_r, (11, 11), (-1, -1), criteria)

            objpoints.append(objp)
            imgpoints_l.append(corners_l2)
            imgpoints_r.append(corners_r2)

    print(f"[INFO] Fitur terdeteksi valid pada {len(objpoints)} pasang gambar.")

    print("[INFO] Melakukan Kalibrasi Single Camera...")
    ret_l, K1, D1, rvecs_l, tvecs_l = cv2.calibrateCamera(objpoints, imgpoints_l, img_shape, None, None)
    ret_r, K2, D2, rvecs_r, tvecs_r = cv2.calibrateCamera(objpoints, imgpoints_r, img_shape, None, None)

    print("[INFO] Melakukan Kalibrasi Stereo...")
    flags = cv2.CALIB_FIX_INTRINSIC
    ret_stereo, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        objpoints, imgpoints_l, imgpoints_r,
        K1, D1, K2, D2, img_shape,
        criteria=criteria, flags=flags
    )

    out_file = os.path.join(config.RESULTS_DIR, f"calib_checkerboard_{baseline_key}.npz")
    np.savez(
        out_file,
        rms_single_l=ret_l, rms_single_r=ret_r, rms_stereo=ret_stereo,
        K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, E=E, F=F,
        img_shape=img_shape
    )

    print("=" * 60)
    print(f"HASIL KALIBRASI CHECKERBOARD ({baseline_key}):")
    print(f" - RMS Single Left  : {ret_l:.4f} px")
    print(f" - RMS Single Right : {ret_r:.4f} px")
    print(f" - RMS Stereo Joint : {ret_stereo:.4f} px")
    print(f" - Estimasi Baseline: {np.linalg.norm(T)*100:.2f} cm (Fisik: {config.BASELINES_CM[baseline_key]} cm)")
    print(f" - Matriks Disimpan : {out_file}")
    print("=" * 60)

if __name__ == "__main__":
    b_key = sys.argv[1] if len(sys.argv) > 1 else "b06"
    calibrate_checkerboard(b_key)
