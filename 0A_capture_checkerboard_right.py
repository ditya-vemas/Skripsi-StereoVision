"""
Script: capture_checkerboard_right.py
Fungsi: Capture Checkerboard Kamera Kanan
"""
import cv2
import os
import importlib

config = importlib.import_module("01_config")

def capture_checkerboard_right():
    save_dir = os.path.join(config.DATASET_DIR, "single_right", "checkerboard")
    os.makedirs(save_dir, exist_ok=True)

    cap = cv2.VideoCapture(config.CAM_RIGHT_ID, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    if not cap.isOpened():
        print(f"[ERROR] Kamera Kanan (Index {config.CAM_RIGHT_ID}) tidak dapat dibuka.")
        return

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    pattern_size = config.CHECKERBOARD_INTERNAL_CORNERS
    count = len([f for f in os.listdir(save_dir) if f.endswith(".png")])

    print(f"[INFO] Capture Checkerboard KAMERA KANAN (ID: {config.CAM_RIGHT_ID}).")
    print("[INFO] Tekan 's' atau SPACE untuk simpan. Tekan 'q' untuk keluar.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, pattern_size, None)

        vis_frame = frame.copy()
        cv2.drawChessboardCorners(vis_frame, pattern_size, corners, found)

        status_color = (0, 255, 0) if found else (0, 0, 255)
        status_text = "READY" if found else "SEARCHING..."
        cv2.putText(vis_frame, f"RIGHT CAM | Saved: {count} | {status_text}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

        cv2.imshow("Capture Checkerboard - RIGHT", vis_frame)

        key = cv2.waitKey(1) & 0xFF
        if key in [ord('s'), 32]:
            if found:
                fn = os.path.join(save_dir, f"img_{count:02d}.png")
                cv2.imwrite(fn, frame)
                print(f"[SAVED RIGHT] -> {fn}")
                count += 1
            else:
                print("[WARNING] Checkerboard tidak terdeteksi!")
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    capture_checkerboard_right()