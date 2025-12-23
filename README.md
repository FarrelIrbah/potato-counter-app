# 🥔 Potato Counter

Sistem penghitung kentang otomatis menggunakan **YOLOv11** dan **Object Tracking** untuk industri pengolahan makanan.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![YOLOv11](https://img.shields.io/badge/YOLOv11-Nano-green.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 📋 Daftar Isi

- [Fitur](#-fitur)
- [Demo](#-demo)
- [Instalasi](#-instalasi)
- [Penggunaan](#-penggunaan)
- [Struktur Project](#-struktur-project)
- [Performa Model](#-performa-model)
- [Teknologi](#-teknologi)
- [Author](#-author)

## ✨ Fitur

- ✅ **Real-time Object Detection** - Deteksi kentang menggunakan YOLOv11
- ✅ **Object Tracking** - Melacak setiap kentang dengan ID unik (ByteTrack)
- ✅ **Counting Line** - Menghitung objek yang melewati garis virtual
- ✅ **Video Processing** - Proses video conveyor belt
- ✅ **Webcam Support** - Real-time counting dari webcam
- ✅ **Web Interface** - Streamlit web app yang user-friendly
- ✅ **Export Results** - Download video hasil dengan counting overlay

## 🎬 Demo

### Counting Line
```
     KENTANG MASUK
          ↓
    ┌─────────────────┐
    │  🥔  🥔  🥔     │
    │       ↓         │
    ├═════════════════┤  ← COUNTING LINE (Magenta)
    │       ↓         │
    │  🥔  🥔  🥔     │
    │  SUDAH DIHITUNG │
    └─────────────────┘
          ↓
     KENTANG KELUAR
```

## 🚀 Instalasi

### Prerequisites
- Python 3.8 atau lebih baru
- pip (Python package manager)
- Webcam (opsional, untuk real-time counting)

### Step 1: Clone/Download Project
```bash
# Buat folder project
mkdir potato-counter-app
cd potato-counter-app
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Siapkan Model
Taruh file `best.pt` (model hasil training) di folder `models/`:
```
potato-counter-app/
└── models/
    └── best.pt
```

## 📖 Penggunaan

### 1. Web App (Streamlit)

Jalankan aplikasi web:
```bash
streamlit run app.py
```

Buka browser di `http://localhost:8501`

**Fitur Web App:**
- Upload video dan proses counting
- Deteksi gambar
- Atur posisi counting line
- Download hasil video

### 2. Command Line (Video)

Proses video dari command line:
```bash
# Basic usage
python counter.py --video path/to/video.mp4

# Dengan custom settings
python counter.py --video video.mp4 --line 60 --output hasil.mp4

# Tanpa preview window
python counter.py --video video.mp4 --no-show
```

### 3. Command Line (Webcam)

Real-time counting dari webcam:
```bash
# Default webcam
python counter.py --webcam

# Webcam tertentu
python counter.py --webcam --camera 1

# Dengan recording
python counter.py --webcam --output recording.mp4
```

**Keyboard Controls (Webcam):**
- `q` - Quit/Exit
- `s` - Screenshot
- `r` - Reset counter

### 4. Command Line Options

```
usage: counter.py [-h] [--video VIDEO] [--webcam] [--camera CAMERA]
                  [--model MODEL] [--line LINE] [--output OUTPUT] [--no-show]

🥔 Potato Counter - Menghitung kentang dengan AI

options:
  -h, --help       show this help message and exit
  --video VIDEO    Path ke video file
  --webcam         Gunakan webcam
  --camera CAMERA  Camera ID untuk webcam (default: 0)
  --model MODEL    Path ke model file (default: models/best.pt)
  --line LINE      Posisi counting line 0-100% (default: 50)
  --output OUTPUT  Path output video
  --no-show        Tidak menampilkan preview
```

## 📁 Struktur Project

```
potato-counter-app/
├── models/
│   └── best.pt          # Model YOLOv11 hasil training
├── videos/
│   └── sample.mp4       # Video test (opsional)
├── outputs/
│   └── counted_xxx.mp4  # Hasil video counting
├── app.py               # Streamlit Web Application
├── counter.py           # CLI counting script
├── requirements.txt     # Python dependencies
└── README.md            # Dokumentasi
```

## 📈 Performa Model

Model ditraining dengan **359 gambar** kentang menggunakan YOLOv11 Nano.

| Metric | Value |
|--------|-------|
| **Precision** | 99.5% |
| **Recall** | 100% |
| **mAP50** | 99.5% |
| **mAP50-95** | 97.7% |
| **Inference Speed** | ~8ms/image |
| **Model Size** | ~5.5 MB |

### Training Details
- **Model**: YOLOv11 Nano
- **Epochs**: 100
- **Image Size**: 640x640
- **Batch Size**: 16
- **Optimizer**: AdamW
- **Dataset Split**: 70% train, 20% valid, 10% test

## 🔧 Teknologi

| Komponen | Teknologi | Versi |
|----------|-----------|-------|
| Object Detection | YOLOv11 | Nano |
| ML Framework | Ultralytics | 8.3+ |
| Object Tracking | ByteTrack | - |
| Computer Vision | OpenCV | 4.8+ |
| Web Framework | Streamlit | 1.28+ |
| Language | Python | 3.8+ |

## 🏭 Aplikasi Industri

Sistem ini dapat digunakan untuk:

1. **Food Processing** - Menghitung kentang di conveyor belt
2. **Quality Control** - Monitoring jumlah produk
3. **Inventory Management** - Tracking produksi
4. **Agricultural Industry** - Sorting dan counting hasil panen
5. **Manufacturing** - Counting objek di production line

## 🎯 Tips untuk Hasil Terbaik

1. **Video Quality** - Gunakan resolusi minimal 480p
2. **Lighting** - Pencahayaan cukup dan merata
3. **Camera Angle** - Posisi kamera tegak lurus dengan conveyor
4. **Line Position** - Sesuaikan dengan arah gerakan objek
5. **Confidence** - Turunkan threshold jika ada objek tidak terdeteksi

## 🐛 Troubleshooting

### Model tidak ditemukan
```
❌ Model tidak ditemukan: models/best.pt
```
**Solusi:** Pastikan file `best.pt` ada di folder `models/`

### Webcam tidak terbuka
```
❌ Tidak bisa membuka webcam
```
**Solusi:** 
- Cek apakah webcam terhubung
- Coba camera ID lain: `--camera 1`
- Pastikan tidak ada aplikasi lain yang menggunakan webcam

### CUDA out of memory
**Solusi:** Model akan otomatis fallback ke CPU jika GPU tidak tersedia

## 📝 License

MIT License - Bebas digunakan untuk keperluan edukasi dan komersial.

## 👨‍💻 Author

**Farrel**  
Computer Vision Project  
Universitas Diponegoro (UNDIP)  
Informatika - 2024

---

<p align="center">
  <b>🥔 Potato Counter</b><br>
  <i>Powered by YOLOv11 + Ultralytics + Streamlit</i>
</p>
