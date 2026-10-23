"""
Script: 13_orange_depth_detection.py
Function: Detect orange object using HSV mask and calculate real-time distance (Z-cm) using stereo depth.
Usage: python 13_orange_depth_detection.py b10 checkerboard
python 13_orange_depth_detection.py b20 checkerboard
python 13_orange_depth_detection.py b30 checkerboard
python 13_orange_depth_detection.py b10 charuco
python 13_orange_depth_detection.py b20 charuco
python 13_orange_depth_detection.py b30 charuco
"""
import cv2
import numpy as np
import os
import sys
import importlib

config = importlib.import_module("01_config")
stereo_matching_module = importlib.import_module("11_stereo_matching")
StereoMatcher = stereo_matching_module.StereoMatcher

def nothing(x):
    pass

def detect_and_measure_hsv(baseline_key="b10", calib_method="checkerboard"):
    calib_file = os.path.join(config.RESULTS_DIR, f"calib_{calib_method}_{baseline_key}.npz")
    if not os.path.exists(calib_file):
        print(f"[ERROR] File kalibrasi tidak ditemukan: {calib_file}")
        return

    # 1. Load Data Kalibrasi
    data = np.load(calib_file)
    K1, D1, K2, D2, R, T = data['K1'], data['D1'], data['K2'], data['D2'], data['R'], data['T']
    img_shape = tuple(data['img_shape'])

    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K1, D1, K2, D2, img_shape, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    map1_l, map2_l = cv2.initUndistortRectifyMap(K1, D1, R1, P1, img_shape, cv2.CV_32FC1)
    map1_r, map2_r = cv2.initUndistortRectifyMap(K2, D2, R2, P2, img_shape, cv2.CV_32FC1)

    # Param Fisika: Focal Length (fx) & Baseline (b dalam cm)
    fx = P1[0, 0]
    baseline_cm = config.BASELINES_CM.get(baseline_key, 10.0)

    # 2. Inisialisasi Kamera Stereo
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_V4L2
    cam_l_id = config.CAM_LEFT_ID
    cam_r_id = config.CAM_RIGHT_ID

    cap_l = cv2.VideoCapture(cam_l_id, backend)
    cap_r = cv2.VideoCapture(cam_r_id, backend)

    for cap in [cap_l, cap_r]:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    matcher = StereoMatcher(num_disparities=96, block_size=7, use_wls=True)

    win_name = f"Orange Depth [{baseline_key.upper()}]"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    # Trackbars HSV
    cv2.createTrackbar("H Min", win_name, 5, 179, nothing)
    cv2.createTrackbar("H Max", win_name, 25, 179, nothing)
    cv2.createTrackbar("S Min", win_name, 100, 255, nothing)
    cv2.createTrackbar("S Max", win_name, 255, 255, nothing)
    cv2.createTrackbar("V Min", win_name, 100, 255, nothing)
    cv2.createTrackbar("V Max", win_name, 255, 255, nothing)

    print(f"[INFO] Running Depth Detector for Baseline: {baseline_key} ({baseline_cm} cm)")
    print(f"[INFO] Focal Length fx: {fx:.2f} px")
    print("[INFO] Jika 'Invalid Depth' terus muncul, tekan tombol 's' di keyboard untuk TUKAR KAMERA KIRI & KANAN.")
    print("[INFO] Tekan 'q' untuk keluar.")

    swap_cameras = False

    while True:
        ret_l, frame_l = cap_l.read()
        ret_r, frame_r = cap_r.read()
        if not ret_l or not ret_r:
            print("[ERROR] Gagal membaca frame kamera.")
            break

        # Jika user menekan 's', tukar input kamera kiri dan kanan
        if swap_cameras:
            img_left_raw, img_right_raw = frame_r, frame_l
        else:
            img_left_raw, img_right_raw = frame_l, frame_r

        rect_l = cv2.remap(img_left_raw, map1_l, map2_l, cv2.INTER_LINEAR)
        rect_r = cv2.remap(img_right_raw, map1_r, map2_r, cv2.INTER_LINEAR)

        # 3. Hitung Disparitas Mentah
        disp_raw = matcher.compute_disparity(rect_l, rect_r)

        # 4. Normalisasi Skala Disparitas (jika format SGBM int16)
        if disp_raw.dtype == np.int16:
            disp_px = disp_raw.astype(np.float32) / 16.0
        else:
            disp_px = disp_raw.astype(np.float32)
            if np.max(disp_px) > 128.0:
                disp_px /= 16.0

        # 5. Baca HSV & Masking
        h_min = cv2.getTrackbarPos("H Min", win_name)
        h_max = cv2.getTrackbarPos("H Max", win_name)
        s_min = cv2.getTrackbarPos("S Min", win_name)
        s_max = cv2.getTrackbarPos("S Max", win_name)
        v_min = cv2.getTrackbarPos("V Min", win_name)
        v_max = cv2.getTrackbarPos("V Max", win_name)

        hsv = cv2.cvtColor(rect_l, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([h_min, s_min, v_min]), np.array([h_max, s_max, v_max]))

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # 6. Deteksi Kontur & Perhitungan Depth
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        output_frame = rect_l.copy()

        if contours:
            c = max(contours, key=cv2.contourArea)
            if cv2.contourArea(c) > 400:
                x, y, w, h = cv2.boundingRect(c)
                cx, cy = x + w // 2, y + h // 2

                # ROI Disparitas
                roi_disp = disp_px[y:y+h, x:x+w]
                valid_disparities = roi_disp[roi_disp > 0.5]

                if len(valid_disparities) > 0:
                    median_disp = np.median(valid_disparities)
                    
                    # Hitung Jarak Z dengan Rumus Fisika Stereo (Z = fx * b / d)
                    z_cm_formula = (fx * baseline_cm) / median_disp

                    label_text = f"Z: {z_cm_formula:.1f} cm (d={median_disp:.1f}px)"
                    color = (0, 255, 0)

                    print(f"[DEBUG] Valid Pixels: {len(valid_disparities)}/{w*h} | Median Disp: {median_disp:.2f} px | Calculated Z: {z_cm_formula:.1f} cm")
                else:
                    label_text = "Invalid Depth (d <= 0)"
                    color = (0, 0, 255)
                    print(f"[DEBUG] Bounding Box Detected, but ALL Disparity <= 0. Try pressing 's' to SWAP cameras!")

                cv2.rectangle(output_frame, (x, y), (x + w, y + h), color, 2)
                cv2.circle(output_frame, (cx, cy), 4, (255, 0, 0), -1)
                cv2.putText(output_frame, label_text, (x, max(y - 10, 25)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Tambahkan status Swap Kamera pada tampilan
        status_str = "SWAPPED (Right=L, Left=R)" if swap_cameras else "NORMAL (Left=L, Right=R)"
        cv2.putText(output_frame, f"Cam Status: {status_str} [Press 's' to swap]", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        combined = np.hstack((output_frame, mask_bgr))

        cv2.imshow(win_name, combined)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            swap_cameras = not swap_cameras
            print(f"[ACTION] Swapped camera inputs! Active mode: {'SWAPPED' if swap_cameras else 'NORMAL'}")

    cap_l.release()
    cap_r.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    b_key = sys.argv[1] if len(sys.argv) > 1 else "b10"
    method = sys.argv[2] if len(sys.argv) > 2 else "checkerboard"
    detect_and_measure_hsv(b_key, method)