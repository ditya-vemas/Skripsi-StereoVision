# Stereo Vision Pipeline

Repositori ini berisi seluruh alur kerja (*pipeline*) pemrosesan *stereo vision* untuk AUV, mulai dari verifikasi kamera, akuisisi gambar, kalibrasi tunggal & stereo (menggunakan metode Checkerboard dan ChArUco), rektifikasi citra, komputasi disparitas StereoSGBM/WLS, hingga estimasi kedalaman 3D serta deteksi objek berwarna oren secara *real-time*.

---

## 📁 Struktur Berkas

```text
stereo_vision_skripsi_numbered/
├── results/                        # Direktori penyimpanan parameter kalibrasi (.npz)
├── 01_config.py                    # Konfigurasi ID kamera, resolusi, & baseline
├── 02_cek_kamera.py                # Verifikasi & indeks kamera stereo
├── 03_cari_zrange.py              # Evaluasi batas jarak pengujian (Z-range)
├── 04_pilih_baseline.py            # Pemilihan skenario jarak baseline
├── 0A_capture_checkerboard_left.py # Akuisisi gambar Checkerboard kamera kiri
├── 0A_capture_checkerboard_right.py# Akuisisi gambar Checkerboard kamera kanan
├── 0B_capture_charuco_left.py      # Akuisisi gambar ChArUco kamera kiri
├── 0B_capture_charuco_right.py     # Akuisisi gambar ChArUco kamera kanan
├── 0C_calibrate_checkerboard_left.py # Kalibrasi tunggal Checkerboard kamera kiri
├── 0C_calibrate_checkerboard_right.py# Kalibrasi tunggal Checkerboard kamera kanan
├── 0D_calibrate_charuco_left.py    # Kalibrasi tunggal ChArUco kamera kiri
├── 0D_calibrate_charuco_right.py   # Kalibrasi tunggal ChArUco kamera kanan
├── 0E_compare_single.py            # Evaluasi perbandingan hasil kalibrasi tunggal
├── 05_capture_checkerboard.py      # Akuisisi dataset stereo Checkerboard
├── 06_capture_charuco.py           # Akuisisi dataset stereo ChArUco
├── 07_calibrate_checkerboard.py    # Kalibrasi pasangan stereo Checkerboard
├── 08_calibrate_charuco.py         # Kalibrasi pasangan stereo ChArUco
├── 09_compare_calibration.py       # Perbandingan nilai error re-proyeksi kalibrasi
├── 10_rectify.py                   # Rektifikasi citra real-time & garis epipolar
├── 11_stereo_matching.py           # Pencocokan stereo & visualisasi Peta Disparitas
├── 12_depth.py                     # Pemetaan kedalaman 3D interaktif
└── 13_orange_depth_detection.py    # Deteksi objek oren HSV & estimasi jarak real-time

🛠️ Persyaratan Sistem
Sistem Operasi: Ubuntu 20.04 / 22.04 LTS (atau Linux berbasis Debian lainnya)

Versi Python: Python 3.10+

Pustaka Utama:

opencv-python / opencv-contrib-python (>= 4.7.0)

numpy

matplotlib

🚀 Panduan Penggunaan
1. Persiapan & Verifikasi Kamera
Jalankan skrip berikut untuk memastikan kamera kiri dan kanan terdeteksi dengan benar:

Bash
python 02_cek_kamera.py
2. Kalibrasi Kamera Tunggal (Monocular Calibration)
Pengambilan dataset dan kalibrasi terpisah untuk masing-masing sensor kamera:

Bash
# Checkerboard
python 0A_capture_checkerboard_left.py
python 0A_capture_checkerboard_right.py
python 0C_calibrate_checkerboard_left.py
python 0C_calibrate_checkerboard_right.py

# ChArUco
python 0B_capture_charuco_left.py
python 0B_capture_charuco_right.py
python 0D_calibrate_charuco_left.py
python 0D_calibrate_charuco_right.py

# Evaluasi Kalibrasi Tunggal
python 0E_compare_single.py
3. Kalibrasi Kamera Stereo (Stereo Calibration)
Ambil dataset pasangan stereo tersinkronisasi lalu lakukan kalibrasi parameter stereo:

Bash
# Pengambilan Gambar Stereo
python 05_capture_checkerboard.py b10
python 06_capture_charuco.py b10

# Kalibrasi Stereo
python 07_calibrate_checkerboard.py b10
python 08_calibrate_charuco.py b10

# Perbandingan Matriks & Re-projection Error
python 09_compare_calibration.py
(Ganti b10 dengan b20 atau b30 sesuai konfigurasi baseline yang digunakan)

4. Rektifikasi Citra & Disparitas
Verifikasi kesejajaran garis epipolar dan peta disparitas:

Bash
# Rektifikasi Citra
python 10_rectify.py b10 checkerboard

# Stereo Matching (Disparitas SGBM)
python 11_stereo_matching.py b10 checkerboard
5. Estimasi Kedalaman & Deteksi Objek Real-Time
Jalankan pemetaan jarak 3D interaktif atau deteksi warna objek oren beserta estimasi jaraknya:

Bash
# Pengukuran Jarak Interaktif pada Dataset Evaluasi
python 12_depth.py b10 checkerboard 40

# Deteksi Objek Oren & Estimasi Jarak Real-Time (dengan Trackbar HSV)
python 13_orange_depth_detection.py b10 checkerboard
