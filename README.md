# 🪖 Sistem Deteksi Penggunaan Helm – Universitas Riau

Sistem deteksi penggunaan helm berbasis **Computer Vision dan Deep Learning** yang dikembangkan menggunakan algoritma **YOLOv8** dan framework **Flask**. Aplikasi ini dirancang untuk mendeteksi pengendara sepeda motor yang menggunakan maupun tidak menggunakan helm secara real-time melalui kamera perangkat.

Sistem dilengkapi dashboard monitoring untuk menampilkan hasil deteksi, statistik pelanggaran, dokumentasi otomatis, serta rekapitulasi hasil pengawasan.

## ✨ Fitur Utama

- **Real-Time Helmet Detection** – Mendeteksi pengendara yang menggunakan helm dan tidak menggunakan helm melalui kamera secara langsung.
- **YOLOv8 Object Detection** – Menggunakan model deep learning YOLO untuk melakukan deteksi objek.
- **Camera Selection** – Mendukung pemilihan kamera yang tersedia pada perangkat, baik laptop maupun smartphone.
- **Live Monitoring Dashboard** – Menampilkan hasil deteksi secara langsung dalam dashboard berbasis web.
- **Automatic Violation Capture** – Mengambil dan menyimpan gambar secara otomatis ketika ditemukan pengendara tanpa helm.
- **Manual Snapshot** – Memungkinkan pengguna mengambil tangkapan layar secara manual.
- **Real-Time Statistics** – Menampilkan jumlah total objek terdeteksi, pengguna helm, dan pelanggar.
- **Violation Logs** – Menyimpan riwayat pelanggaran beserta waktu kejadian dan dokumentasi gambar.
- **Pause & Resume Monitoring** – Menghentikan sementara dan melanjutkan proses monitoring.
- **Export Report** – Mengunduh rekapitulasi hasil deteksi dalam format TXT.
- **System Performance Monitoring** – Menampilkan informasi performa sistem seperti FPS, latency, inference time, penggunaan CPU, RAM, dan GPU.

## 🛠️ Teknologi yang Digunakan

| Teknologi | Kegunaan |
|---|---|
| Python | Bahasa pemrograman utama |
| Flask | Backend web application |
| YOLOv8 | Object detection |
| Ultralytics | Framework implementasi YOLO |
| OpenCV | Pengolahan citra dan video |
| NumPy | Pemrosesan data gambar |
| PyTorch | Framework deep learning |
| Flask-CORS | Komunikasi lintas domain |
| HTML, CSS, JavaScript | Frontend dashboard |
| Browser MediaDevices API | Mengakses kamera perangkat |
| PSUtil | Monitoring penggunaan CPU dan RAM |

## 📂 Struktur Project

```text
deteksi_helm_unri/
│
├── templates/
│   └── index.html          # Frontend dashboard
│
├── snapshots/              # Penyimpanan hasil tangkapan
│   └── YYYY-MM-DD/
│
├── app.py                  # Backend Flask dan YOLOv8
├── best.pt                 # Model YOLOv8 hasil training
├── requirements.txt        # Daftar dependensi Python
└── README.md               # Dokumentasi project
```

## ⚙️ Instalasi dan Konfigurasi

### 1. Clone Repository

```bash
git clone https://github.com/ox1dized/deteksi_helm_unri.git
```

Masuk ke direktori project:

```bash
cd deteksi_helm_unri
```

### 2. Buat Virtual Environment

```bash
python -m venv venv
```

Aktifkan virtual environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Pastikan dependensi tambahan yang digunakan oleh aplikasi juga terpasang:

```bash
pip install flask-cors numpy psutil torch
```

Untuk instalasi PyTorch dengan dukungan GPU NVIDIA, sesuaikan versi instalasi dengan CUDA dan perangkat yang digunakan melalui [PyTorch Installation Guide](https://pytorch.org/get-started/locally/).

### 4. Persiapkan Model YOLOv8

Pastikan file model `best.pt` tersedia di direktori utama project.

File tersebut merupakan model hasil training yang digunakan untuk melakukan deteksi penggunaan helm.

### 5. Jalankan Aplikasi

```bash
python app.py
```

Secara default, aplikasi berjalan pada:

```text
http://localhost:5000
```

Buka alamat tersebut melalui browser untuk mengakses dashboard.

> Catatan: Pastikan blok `if __name__ == "__main__":` pada `app.py` berada di bagian paling bawah setelah seluruh fungsi didefinisikan. Pada versi repository saat ini, blok tersebut berada sebelum fungsi monitoring sistem.

## 📸 Tampilan dan Penggunaan Aplikasi

### Dashboard Monitoring

Dashboard menyediakan tampilan hasil deteksi kamera beserta statistik penggunaan helm.

### Kontrol Kamera

Pengguna dapat:
- Memilih kamera yang akan digunakan.
- Mengganti perangkat kamera.
- Menjeda proses monitoring.
- Melanjutkan proses monitoring.
- Mengambil snapshot secara manual.

### Statistik Deteksi

Sistem menampilkan tiga indikator utama:

| Indikator | Keterangan |
|---|---|
| Total | Jumlah objek yang terdeteksi |
| Helm | Jumlah objek yang dikategorikan menggunakan helm |
| Pelanggar | Jumlah objek yang dikategorikan tidak menggunakan helm |

### Dokumentasi Pelanggaran

Ketika sistem mendeteksi pengendara tanpa helm, sistem akan:
1. Mengidentifikasi objek menggunakan model YOLOv8.
2. Melakukan tracking ID objek apabila tersedia.
3. Mengambil gambar hasil deteksi.
4. Menyimpan gambar ke direktori `snapshots/`.
5. Mencatat waktu dan status pelanggaran.
6. Memperbarui statistik dashboard.

### Export Rekapitulasi

Pengguna dapat mengunduh laporan pengawasan dalam format `.txt` yang berisi:
- Tanggal pengawasan.
- Total objek terdeteksi.
- Jumlah pengguna helm.
- Jumlah pelanggar.
- Riwayat pelanggaran terbaru.

## 🔌 API Endpoints

Backend menyediakan beberapa endpoint untuk komunikasi antara frontend dan server.

| Method | Endpoint | Fungsi |
|---|---|---|
| GET | `/` | Menampilkan dashboard |
| POST | `/process_frame` | Memproses frame kamera menggunakan YOLOv8 |
| GET | `/get_stats` | Mengambil statistik dan informasi sistem |
| POST | `/reset_stats` | Mengatur ulang statistik dan log |
| GET | `/export_log` | Mengunduh rekapitulasi dalam format TXT |
| GET | `/toggle_camera/pause` | Menjeda monitoring |
| GET | `/toggle_camera/resume` | Melanjutkan monitoring |
| GET | `/snapshot` | Mengambil dan mengunduh snapshot |
| GET | `/snapshots/<filename>` | Mengakses dokumentasi snapshot |

## 📊 Monitoring Performa Sistem

Selain melakukan deteksi objek, aplikasi juga menyediakan pemantauan performa server yang meliputi:

- **FPS:** Jumlah frame yang diproses setiap detik.
- **Latency:** Total waktu pemrosesan setiap frame.
- **Inference Time:** Waktu yang dibutuhkan model YOLOv8 untuk melakukan deteksi.
- **CPU Usage:** Persentase penggunaan CPU.
- **RAM Usage:** Persentase dan kapasitas RAM yang digunakan.
- **GPU Monitoring:** Informasi perangkat GPU, penggunaan memori, dan utilisasi GPU apabila tersedia.

Data performa juga dicatat ke dalam file `metrics.txt`.

## ⚠️ Catatan Penggunaan

1. Pastikan perangkat memiliki kamera yang berfungsi.
2. Browser harus mendapatkan izin akses kamera.
3. Akses kamera melalui browser memerlukan HTTPS atau localhost.
4. Pastikan model `best.pt` tersedia sebelum menjalankan aplikasi.
5. Pastikan seluruh dependensi Python sudah terinstal.
6. Jika menggunakan server berbeda dari konfigurasi awal, sesuaikan variabel `NGROK_URL` pada `templates/index.html` dengan alamat backend yang digunakan.
7. Akurasi deteksi bergantung pada kualitas model, pencahayaan, jarak kamera, dan kondisi lingkungan.
8. Penggunaan GPU bersifat opsional, tetapi dapat membantu meningkatkan performa inferensi.

## 🎯 Tujuan Pengembangan

Project ini dikembangkan sebagai implementasi teknologi Computer Vision dan Deep Learning untuk membantu proses pengawasan serta meningkatkan kesadaran terhadap pentingnya penggunaan helm bagi pengendara sepeda motor, khususnya di lingkungan Universitas Riau.

Dengan memanfaatkan teknologi deteksi objek secara real-time, sistem diharapkan dapat membantu proses identifikasi pelanggaran lalu lintas secara lebih efektif dan terdokumentasi.

## 👨‍💻 Developer

**Muhammad Ikram Syafwan**

GitHub: [@ox1dized](https://github.com/ox1dized)

Repository: [deteksi_helm_unri](https://github.com/ox1dized/deteksi_helm_unri)

---

<p align="center">
  Developed with ❤️ using Python, Flask, and YOLOv8.
</p>
