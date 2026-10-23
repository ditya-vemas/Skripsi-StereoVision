"""
Script: calibrate_checkerboard_right.py
Fungsi: Kalibrasi Checkerboard Kamera Kanan
"""
import cv2
import numpy as np
import glob
import os
import importlib

config = importlib.import_module("01_config")

def calibrate_right():
    img_dir = os.path.join(config.DATASET_DIR, "single_right", "checkerboard")
    images = sorted(glob.glob(os.path.join(img_dir, "*.png")))

    if len(images) == 0:
        print(f"[ERROR] Tidak ada gambar di: {img_dir}")
        return

    pattern_size = config.CHECKERBOARD_INTERNAL_CORNERS
    sq_size = config.CHECKERBOARD_SQUARE_SIZE_M

    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2) * sq_size

    objpoints, imgpoints = [], []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    img_shape = None

    for fname in images:
        img = cv2.imread(fname)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img_shape is None:
            img_shape = gray.shape[::-1]

        found, corners = cv2.findChessboardCorners(gray, pattern_size, None)
        if found:
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            objpoints.append(objp)
            imgpoints.append(corners2)

    rms, K, D, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, img_shape, None, None)

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    out_file = os.path.join(config.RESULTS_DIR, "calib_single_right_checkerboard.npz")
    np.savez(out_file, rms=rms, K=K, D=D, rvecs=rvecs, tvecs=tvecs, img_shape=img_shape)

    print("=" * 60)
    print("HASIL KALIBRASI KAMERA KANAN (CHECKERBOARD):")
    print(f" - RMS Error : {rms:.4f} px")
    print(f" - fx, fy    : {K[0,0]:.2f}, {K[1,1]:.2f} px")
    print(f" - cx, cy    : {K[0,2]:.2f}, {K[1,2]:.2f}")
    print(f" - Saved to  : {out_file}")
    print("=" * 60)

if __name__ == "__main__":
    calibrate_right()