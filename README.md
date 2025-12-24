# Fish Detection API (Proyek Skripsi)

Proyek ini adalah bagian dari penelitian skripsi yang bertujuan untuk mendeteksi jenis ikan menggunakan *Deep Learning*. Repository ini berfungsi sebagai **Backend API** yang memproses gambar yang dikirimkan oleh aplikasi mobile dan mengembalikan hasil deteksi berupa jenis ikan dan koordinat bounding box.

API ini dibangun menggunakan **Flask** dan menggunakan framework **MMDetection** untuk menjalankan model deteksi objek.

## 🔗 Repository Terkait

Proyek ini terdiri dari tiga bagian utama yang saling terhubung:

1.  **[FishDetectionTrain](https://github.com/Blauzaa/FishDetectionTrain)**: Repository ini digunakan untuk **melatih (training)** model deteksi objek. Berisi dataset, konfigurasi training, dan script untuk menghasilkan file model (`.pth`).
2.  **[FishDetectionAPI](https://github.com/Blauzaa/FishDetectionAPI)** (Repository Ini): Bertugas sebagai **penghubung (bridge)** antara model yang sudah dilatih dengan aplikasi pengguna. Menerima request gambar, melakukan inferensi, dan mengirimkan hasil balik.
3.  **[FishDetectionApp](https://github.com/Blauzaa/FishDetectionApp)**: Aplikasi **Mobile (Flutter)** yang digunakan oleh pengguna akhir untuk mengambil gambar ikan dan melihat hasil deteksinya.

## 📂 Struktur Folder

Berikut adalah penjelasan singkat mengenai file dan folder penting dalam proyek ini:

-   **`api.py`**: File utama aplikasi Flask. Mengatur endpoint API, memuat model, dan memproses request.
-   **`Dockerfile`**: Konfigurasi untuk membangun image Docker aplikasi ini, memudahkan deployment.
-   **`requirements.txt`**: Daftar pustaka Python yang diperlukan untuk menjalankan aplikasi.
-   **`mmdetection/`**: Folder framework MMDetection (perlu di-clone/install).
-   **`*.pth`** (contoh: `best_coco_bbox_mAP_epoch_140.pth`): File checkpoint model hasil training yang digunakan untuk prediksi.
-   **`run_testing.py`**: Script utilitas untuk menguji model secara lokal tanpa melalui API.

## 🛠️ Persiapan Lingkungan (Environment Setup)

Untuk menjalankan proyek ini di komputer lokal, pastikan Anda memiliki:

-   **Python 3.8** atau lebih baru.
-   **CUDA** (Opsional, tapi sangat disarankan jika memiliki GPU NVIDIA agar inferensi lebih cepat).

### Langkah Instalasi

1.  **Clone Repository**
    ```bash
    git clone https://github.com/Blauzaa/FishDetectionAPI.git
    cd FishDetectionAPI
    ```

2.  **Buat Virtual Environment (Disarankan)**
    ```bash
    python -m venv venv
    # Windows
    venv\Scripts\activate
    # Linux/Mac
    source venv/bin/activate
    ```

3.  **Install Dependencies Dasar**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Install PyTorch & MMDetection**
    Instalasi MMDetection bisa sedikit rumit tergantung sistem operasi dan versi CUDA. Disarankan menggunakan `openmim`:
    ```bash
    pip install openmim
    mim install mmengine
    mim install "mmcv>=2.0.0"
    mim install mmdet
    ```
    *Pastikan versi PyTorch sesuai dengan versi CUDA Anda. Cek [situs resmi PyTorch](https://pytorch.org/).*

5.  **Siapkan Model**
    Pastikan file model (`.pth`) yang ingin digunakan sudah ada di root folder proyek. Sesuaikan variabel `CHECKPOINT_FILE` di dalam `api.py` jika nama file berbeda.

## 🚀 Cara Menggunakan (Usage)

### Menjalankan Server API

Jalankan perintah berikut di terminal:

```bash
python api.py
```

Jika berhasil, Anda akan melihat output seperti:
```
--- Memuat model ke device: cuda:0 ---
...
--- Model berhasil dimuat. Server siap menerima request. ---
 * Running on http://0.0.0.0:8080/ (Press CTRL+C to quit)
```

### Menggunakan API

API ini memiliki satu endpoint utama:

-   **URL**: `/predict`
-   **Method**: `POST`
-   **Content-Type**: `application/json`

#### Format Request Body
```json
{
    "image": "base64_encoded_string_of_image",
    "confidence_threshold": 0.3
}
```
-   `image`: String gambar yang di-encode dalam format Base64.
-   `confidence_threshold`: (Opsional) Batas minimal akurasi untuk deteksi (default: 0.3).

#### Format Response
```json
{
    "original_image_size": {
        "width": 1080,
        "height": 1920
    },
    "boxes": [
        {
            "box": [100.5, 200.0, 300.5, 400.0],
            "label": "Goldfish",
            "score": 0.95
        }
    ],
    "recapitulation": {
        "Goldfish": 1
    },
    "total_detected": 1
}
```

## 🐳 Deployment dengan Docker

Jika ingin menjalankan menggunakan Docker:

1.  Build image:
    ```bash
    docker build -t fish-detection-api .
    ```
2.  Jalankan container:
    ```bash
    docker run -p 8080:8080 --gpus all fish-detection-api
    ```
    *(Flag `--gpus all` diperlukan jika menggunakan GPU).*
