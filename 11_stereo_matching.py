"""
Script: 11_stereo_matching.py
Function: Dynamic Disparity Map computation using StereoSGBM & optional WLS Filter.
Usage: python 11_stereo_matching.py [b10|b20|b30] [checkerboard|charuco]

python 11_stereo_matching.py b10 checkerboard
python 11_stereo_matching.py b20 checkerboard
python 11_stereo_matching.py b30 checkerboard
python 11_stereo_matching.py b10 charuco
python 11_stereo_matching.py b20 charuco
python 11_stereo_matching.py b30 charuco
"""
import cv2
import numpy as np
import os
import sys
import importlib

config = importlib.import_module("01_config")

class StereoMatcher:
    def __init__(self, num_disparities=64, block_size=9, use_wls=False):
        # numDisparities harus selalu habis dibagi 16
        self.num_disparities = max(16, (num_disparities // 16) * 16)
        self.block_size = block_size if block_size % 2 != 0 else block_size + 1
        self.use_wls = use_wls

        self.matcher_left = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=self.num_disparities,
            blockSize=self.block_size,
            P1=8 * 3 * (self.block_size ** 2),
            P2=32 * 3 * (self.block_size ** 2),
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32,
            preFilterCap=63,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
        )

        # Inisialisasi WLS Filter jika modul ximgproc tersedia
        if self.use_wls and hasattr(cv2, 'ximgproc'):
            self.matcher_right = cv2.ximgproc.createRightMatcher(self.matcher_left)
            self.wls_filter = cv2.ximgproc.createDisparityWLSFilter(matcher_left=self.matcher_left)
            self.wls_filter.setLambda(8000)
            self.wls_filter.setSigmaColor(1.5)

    def update_params(self, num_disparities, block_size):
        self.num_disparities = max(16, (num_disparities // 16) * 16)
        self.block_size = block_size if block_size % 2 != 0 else block_size + 1

        self.matcher_left.setNumDisparities(self.num_disparities)
        self.matcher_left.setBlockSize(self.block_size)
        self.matcher_left.setP1(8 * 3 * (self.block_size ** 2))
        self.matcher_left.setP2(32 * 3 * (self.block_size ** 2))

    def compute_disparity(self, rect_left, rect_right):
        gray_l = cv2.cvtColor(rect_left, cv2.COLOR_BGR2GRAY) if len(rect_left.shape) == 3 else rect_left
        gray_r = cv2.cvtColor(rect_right, cv2.COLOR_BGR2GRAY) if len(rect_right.shape) == 3 else rect_right

        if self.use_wls and hasattr(cv2, 'ximgproc'):
            disp_l = self.matcher_left.compute(gray_l, gray_r)
            disp_r = self.matcher_right.compute(gray_r, gray_l)
            filtered_disp = self.wls_filter.filter(disp_l, gray_l, disparity_map_right=disp_r)
            disp_raw = filtered_disp.astype(np.float32) / 16.0
        else:
            disp_raw = self.matcher_left.compute(gray_l, gray_r).astype(np.float32) / 16.0

        return disp_raw

    def visualize_disparity(self, disparity):
        # Masking area tidak valid (disparitas <= 0)
        valid_mask = disparity > 0
        disp_vis = np.zeros_like(disparity, dtype=np.uint8)

        if np.any(valid_mask):
            valid_disp = disparity[valid_mask]
            min_val, max_val = valid_disp.min(), valid_disp.max()
            if max_val > min_val:
                norm_disp = ((disparity - min_val) / (max_val - min_val) * 255.0)
                disp_vis[valid_mask] = norm_disp[valid_mask].astype(np.uint8)

        colored_disp = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)
        # Jadikan piksel tidak valid berwarna hitam murni
        colored_disp[~valid_mask] = [0, 0, 0]
        return colored_disp


def nothing(x):
    pass


if __name__ == "__main__":
    b_key = sys.argv[1] if len(sys.argv) > 1 else "b10"
    calib_method = sys.argv[2] if len(sys.argv) > 2 else "checkerboard"

    # Load File Kalibrasi
    npz_path = os.path.join(config.RESULTS_DIR, f"calib_{calib_method}_{b_key}.npz")
    if not os.path.exists(npz_path):
        print(f"[ERROR] File kalibrasi tidak ditemukan: {npz_path}")
        sys.exit(1)

    data = np.load(npz_path)
    K1, D1, K2, D2, R, T = data['K1'], data['D1'], data['K2'], data['D2'], data['R'], data['T']
    img_shape = tuple(data['img_shape'])

    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K1, D1, K2, D2, img_shape, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    map1_l, map2_l = cv2.initUndistortRectifyMap(K1, D1, R1, P1, img_shape, cv2.CV_32FC1)
    map1_r, map2_r = cv2.initUndistortRectifyMap(K2, D2, R2, P2, img_shape, cv2.CV_32FC1)

    # Inisialisasi Kamera & Matcher
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_V4L2
    cap_l = cv2.VideoCapture(config.CAM_LEFT_ID, backend)
    cap_r = cv2.VideoCapture(config.CAM_RIGHT_ID, backend)

    for cap in [cap_l, cap_r]:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    matcher = StereoMatcher(num_disparities=64, block_size=9, use_wls=True)

    # Buat Window & Trackbars Tuning
    win_name = f"Disparity Map Test [{b_key.upper()} - {calib_method.upper()}]"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.createTrackbar("Num Disp (/16)", win_name, 4, 16, nothing)  # 4 * 16 = 64
    cv2.createTrackbar("Block Size", win_name, 4, 15, nothing)     # (4 * 2) + 1 = 9

    print(f"[INFO] Menjalankan Stereo Matching Live Tuning ({b_key}). Tekan 'q' untuk keluar.")

    while True:
        ret_l, frame_l = cap_l.read()
        ret_r, frame_r = cap_r.read()

        if not ret_l or not ret_r:
            break

        rect_l = cv2.remap(frame_l, map1_l, map2_l, cv2.INTER_LINEAR)
        rect_r = cv2.remap(frame_r, map1_r, map2_r, cv2.INTER_LINEAR)

        # Baca nilai Trackbar
        num_disp_val = max(1, cv2.getTrackbarPos("Num Disp (/16)", win_name)) * 16
        block_size_val = (cv2.getTrackbarPos("Block Size", win_name) * 2) + 1

        matcher.update_params(num_disp_val, block_size_val)

        disp = matcher.compute_disparity(rect_l, rect_r)
        disp_vis = matcher.visualize_disparity(disp)

        combined = np.hstack((rect_l, disp_vis))
        cv2.imshow(win_name, combined)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap_l.release()
    cap_r.release()
    cv2.destroyAllWindows()