"""
Script: 06_capture_charuco.py

python 06_capture_charuco.py b10
python 06_capture_charuco.py b20
python 06_capture_charuco.py b30

Function: Synchronized dataset acquisition for ChArUco calibration.
"""
import cv2
import numpy as np
import os
import sys
import importlib
config = importlib.import_module("01_config")

def get_charuco_board():
    dictionary = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICT_ID)
    board = cv2.aruco.CharucoBoard(
        (config.CHARUCO_SQUARES_X, config.CHARUCO_SQUARES_Y),
        config.CHARUCO_SQUARE_LENGTH_M,
        config.CHARUCO_MARKER_LENGTH_M,
        dictionary
    )
    return dictionary, board

def capture_charuco(baseline_key):
    if baseline_key not in config.BASELINES_CM:
        print(f"[ERROR] Baseline key '{baseline_key}' tidak valid.")
        return

    save_dir = os.path.join(config.DATASET_DIR, baseline_key, "charuco")
    os.makedirs(save_dir, exist_ok=True)

    dictionary, board = get_charuco_board()
    
    if hasattr(cv2.aruco, 'CharucoDetector'):
        detector = cv2.aruco.CharucoDetector(board)
        legacy_mode = False
    else:
        legacy_mode = True

    cap_l = cv2.VideoCapture(config.CAM_LEFT_ID)
    cap_r = cv2.VideoCapture(config.CAM_RIGHT_ID)
    for cap in [cap_l, cap_r]:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    count = len([f for f in os.listdir(save_dir) if f.startswith("left_")])

    print(f"[INFO] Capture ChArUco for Baseline: {baseline_key} ({config.BASELINES_CM[baseline_key]} cm)")
    print("[INFO] Press 'SPACE' / 's' to save. Press 'q' to quit.")

    while True:
        ret_l, frame_l = cap_l.read()
        ret_r, frame_r = cap_r.read()
        if not ret_l or not ret_r:
            break

        vis_l, vis_r = frame_l.copy(), frame_r.copy()

        if not legacy_mode:
            c_corners_l, c_ids_l, _, _ = detector.detectBoard(frame_l)
            c_corners_r, c_ids_r, _, _ = detector.detectBoard(frame_r)
        else:
            m_corners_l, m_ids_l, _ = cv2.aruco.detectMarkers(frame_l, dictionary)
            m_corners_r, m_ids_r, _ = cv2.aruco.detectMarkers(frame_r, dictionary)
            
            c_corners_l, c_ids_l = None, None
            c_corners_r, c_ids_r = None, None
            if m_ids_l is not None and len(m_ids_l) > 0:
                _, c_corners_l, c_ids_l = cv2.aruco.interpolateCornersCharuco(m_corners_l, m_ids_l, frame_l, board)
            if m_ids_r is not None and len(m_ids_r) > 0:
                _, c_corners_r, c_ids_r = cv2.aruco.interpolateCornersCharuco(m_corners_r, m_ids_r, frame_r, board)

        valid_l = c_ids_l is not None and len(c_ids_l) >= 4
        valid_r = c_ids_r is not None and len(c_ids_r) >= 4

        if c_corners_l is not None and c_ids_l is not None:
            cv2.aruco.drawDetectedCornersCharuco(vis_l, c_corners_l, c_ids_l)
        if c_corners_r is not None and c_ids_r is not None:
            cv2.aruco.drawDetectedCornersCharuco(vis_r, c_corners_r, c_ids_r)

        status_color = (0, 255, 0) if (valid_l and valid_r) else (0, 0, 255)
        status_text = f"READY (L:{len(c_ids_l) if valid_l else 0}, R:{len(c_ids_r) if valid_r else 0})" if (valid_l and valid_r) else "SEARCHING..."

        cv2.putText(vis_l, f"Count: {count} | {status_text}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

        combined = np.hstack((vis_l, vis_r))
        cv2.imshow(f"Capture ChArUco - {baseline_key}", combined)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s') or key == 32:
            if valid_l and valid_r:
                fn_l = os.path.join(save_dir, f"left_{count:02d}.png")
                fn_r = os.path.join(save_dir, f"right_{count:02d}.png")
                cv2.imwrite(fn_l, frame_l)
                cv2.imwrite(fn_r, frame_r)
                print(f"[SAVED] Pair {count:02d} -> {fn_l}")
                count += 1
            else:
                print("[WARNING] Minimal 4 corner ChArUco harus terdeteksi di kedua kamera!")
        elif key == ord('q'):
            break

    cap_l.release()
    cap_r.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    b_key = sys.argv[1] if len(sys.argv) > 1 else "b06"
    capture_charuco(b_key)
