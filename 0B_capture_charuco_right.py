"""
Script: capture_charuco_right.py
Fungsi: Capture ChArUco Kamera Kanan (Kompatibel OpenCV 4.7+)
"""
import cv2
import os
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

def capture_charuco_right():
    save_dir = os.path.join(config.DATASET_DIR, "single_right", "charuco")
    os.makedirs(save_dir, exist_ok=True)

    dictionary = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICT_ID)
    board = cv2.aruco.CharucoBoard(
        (config.CHARUCO_SQUARES_X, config.CHARUCO_SQUARES_Y),
        config.CHARUCO_SQUARE_LENGTH_M,
        config.CHARUCO_MARKER_LENGTH_M,
        dictionary
    )

    cap = cv2.VideoCapture(config.CAM_RIGHT_ID, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    if not cap.isOpened():
        print(f"[ERROR] Kamera Kanan (Index {config.CAM_RIGHT_ID}) tidak dapat dibuka.")
        return

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    count = len([f for f in os.listdir(save_dir) if f.endswith(".png")])
    print(f"[INFO] Capture ChArUco KAMERA KANAN (ID: {config.CAM_RIGHT_ID}). Tekan 's' simpan, 'q' keluar.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        c_corners, c_ids = detect_charuco(gray, board, dictionary)

        vis_frame = frame.copy()
        valid = (c_ids is not None and len(c_ids) >= 4)

        if valid:
            cv2.aruco.drawDetectedCornersCharuco(vis_frame, c_corners, c_ids)

        status_color = (0, 255, 0) if valid else (0, 0, 255)
        num_corners = len(c_ids) if valid else 0
        cv2.putText(vis_frame, f"RIGHT CAM | Saved: {count} | Corners: {num_corners}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

        cv2.imshow("Capture ChArUco - RIGHT", vis_frame)

        key = cv2.waitKey(1) & 0xFF
        if key in [ord('s'), 32]:
            if valid:
                fn = os.path.join(save_dir, f"img_{count:02d}.png")
                cv2.imwrite(fn, frame)
                print(f"[SAVED RIGHT] -> {fn}")
                count += 1
            else:
                print("[WARNING] Minimal 4 titik sudut ChArUco harus terdeteksi!")
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    capture_charuco_right()