"""
Script: 12_depth.py
Function: Calculates 3D Depth Map (Z-distance in meters/cm) and interactive ROI distance measure.

python 12_depth.py b10 checkerboard
python 12_depth.py b20 checkerboard
python 12_depth.py b30 checkerboard
python 12_depth.py b10 charuco
python 12_depth.py b20 charuco
python 12_depth.py b30 charuco
"""
"""
Script: 12_depth_live.py
Function: Real-time 3D Depth Map and interactive distance measurement from live camera.
Usage: python 12_depth_live.py [b10|b20|b30] [checkerboard|charuco]
"""
import cv2
import numpy as np
import os
import sys
import importlib

config = importlib.import_module("01_config")
stereo_matching_module = importlib.import_module("11_stereo_matching")
StereoMatcher = stereo_matching_module.StereoMatcher

def run_live_depth(baseline_key="b10", calib_method="checkerboard"):
    calib_file = os.path.join(config.RESULTS_DIR, f"calib_{calib_method}_{baseline_key}.npz")
    if not os.path.exists(calib_file):
        print(f"[ERROR] File kalibrasi tidak ditemukan: {calib_file}")
        return

    # Load Data Kalibrasi
    data = np.load(calib_file)
    K1, D1, K2, D2, R, T = data['K1'], data['D1'], data['K2'], data['D2'], data['R'], data['T']
    img_shape = tuple(data['img_shape'])

    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K1, D1, K2, D2, img_shape, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    map1_l, map2_l = cv2.initUndistortRectifyMap(K1, D1, R1, P1, img_shape, cv2.CV_32FC1)
    map1_r, map2_r = cv2.initUndistortRectifyMap(K2, D2, R2, P2, img_shape, cv2.CV_32FC1)

    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_V4L2
    cap_l = cv2.VideoCapture(config.CAM_LEFT_ID, backend)
    cap_r = cv2.VideoCapture(config.CAM_RIGHT_ID, backend)

    for cap in [cap_l, cap_r]:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    matcher = StereoMatcher(num_disparities=64, block_size=9, use_wls=True)
    clicked_pt = None

    def on_mouse_click(event, x, y, flags, param):
        nonlocal clicked_pt
        if event == cv2.EVENT_LBUTTONDOWN:
            w_single = config.FRAME_WIDTH
            x_norm = x % w_single
            y_norm = min(y, config.FRAME_HEIGHT - 1)
            clicked_pt = (x_norm, y_norm)

    win_name = f"Live Depth [{baseline_key.upper()} - {calib_method.upper()}]"
    cv2.namedWindow(win_name)
    cv2.setMouseCallback(win_name, on_mouse_click)

    print("[INFO] Live Depth Estimator Berjalan.")
    print("[INFO] Klik pada objek di layar untuk melihat jarak Z (cm) secara real-time.")
    print("[INFO] Tekan 'q' untuk keluar.")

    while True:
        ret_l, frame_l = cap_l.read()
        ret_r, frame_r = cap_r.read()
        if not ret_l or not ret_r:
            break

        rect_l = cv2.remap(frame_l, map1_l, map2_l, cv2.INTER_LINEAR)
        rect_r = cv2.remap(frame_r, map1_r, map2_r, cv2.INTER_LINEAR)

        disp = matcher.compute_disparity(rect_l, rect_r)
        disp_vis = matcher.visualize_disparity(disp)

        points_3d = cv2.reprojectImageTo3D(disp, Q)
        depth_map_m = points_3d[:, :, 2]

        display_left = rect_l.copy()
        if clicked_pt is not None:
            cx, cy = clicked_pt
            d_val = disp[cy, cx]
            z_m = depth_map_m[cy, cx]

            if d_val > 0 and not np.isinf(z_m) and not np.isnan(z_m):
                z_cm = z_m * 100.0
                text = f"Z: {z_cm:.1f} cm"
                cv2.circle(display_left, (cx, cy), 5, (0, 255, 0), -1)
                cv2.putText(display_left, text, (cx + 10, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        combined = np.hstack((display_left, disp_vis))
        cv2.imshow(win_name, combined)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap_l.release()
    cap_r.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    b_key = sys.argv[1] if len(sys.argv) > 1 else "b10"
    method = sys.argv[2] if len(sys.argv) > 2 else "checkerboard"
    run_live_depth(b_key, method)