"""
Configuration file for Stereo Vision Skripsi (Underwater AUV)
Target: Baseline comparison & Calibration (Checkerboard vs ChArUco)
"""
import cv2
import numpy as np
import os

# --- CAMERA PARAMETERS ---
CAM_LEFT_ID = 2
CAM_RIGHT_ID = 4     # Index kamera kanan
FRAME_WIDTH = 640    # Turunkan dari 1280 ke 640
FRAME_HEIGHT = 480   # Turunkan dari 720 ke 480
FPS = 30

# Specs underwater refraction
FOV_AIR_DEG = 110.0
N_AIR = 1.000
N_WATER = 1.333

# FOV calculation underwater using Snell's Law approximation
fov_air_rad = np.radians(FOV_AIR_DEG)
fov_water_rad = 2 * np.arcsin(np.sin(fov_air_rad / 2) / N_WATER)
FOV_WATER_DEG = np.degrees(fov_water_rad)

# --- AUV & BASELINE CONSTRAINTS ---
AUV_WIDTH_CM = 45.0
MAX_BASELINE_CM = 30.0
BASELINES_CM = {
    'b10': 10.0,
    'b20': 20.0,
    'b30': 30.0
}

# --- CALIBRATION TARGET SPECIFICATIONS ---
CHECKERBOARD_SQUARES = (8, 6)
CHECKERBOARD_INTERNAL_CORNERS = (CHECKERBOARD_SQUARES[0] - 1, CHECKERBOARD_SQUARES[1] - 1) # (7, 5)
CHECKERBOARD_SQUARE_SIZE_MM = 23.0
CHECKERBOARD_SQUARE_SIZE_M = CHECKERBOARD_SQUARE_SIZE_MM / 1000.0

CHARUCO_SQUARES_X = 8
CHARUCO_SQUARES_Y = 6
CHARUCO_SQUARE_LENGTH_M = 0.023
CHARUCO_MARKER_LENGTH_M = 0.017
ARUCO_DICT_ID = cv2.aruco.DICT_5X5_50

# --- DIRECTORY PATHS ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

def setup_directories():
    """Create directory structure for dataset and results."""
    for b_key in BASELINES_CM.keys():
        for target in ['checkerboard', 'charuco', 'eval']:
            os.makedirs(os.path.join(DATASET_DIR, b_key, target), exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("[INFO] Directories initialized successfully.")

if __name__ == "__main__":
    setup_directories()
    print(f"FOV Air: {FOV_AIR_DEG:.2f}° | FOV Water: {FOV_WATER_DEG:.2f}°")
