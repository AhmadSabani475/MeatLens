---
title: MeatLens - Deteksi Kesegaran Daging (PCD)
emoji: 🥩
colorFrom: red
colorTo: green
sdk: gradio
sdk_version: 5.20.0
app_file: hf_app.py
pinned: false
---

# 🥩 MeatLens — Sistem Deteksi Kesegaran Daging Berbasis Pengolahan Citra Digital (PCD)

**MeatLens** adalah sistem klasifikasi tingkat kesegaran daging (**FRESH**, **HALF-FRESH**, **SPOILED**) berbasis metode **Pengolahan Citra Digital (PCD) klasik** yang menggabungkan ekstraksi fitur warna multi-ruang (*RGB*, *HSV*, *CIE L\*a\*b\**) dan fitur tekstur (*GLCM* & *Local Binary Pattern*).

Proyek ini dilengkapi dengan **Web App (Streamlit)** serta **REST API (FastAPI)** yang siap diintegrasikan dengan aplikasi *frontend* Mobile (Flutter / React Native / Android).

---

## ✨ Fitur Utama
- **Pipeline Preprocessing Terstandar:** *Downscaling* proporsional → *Gaussian Blur Denoising* → *Adaptive Contrast Enhancement* (**CLAHE** pada *channel* $L^*$ di ruang warna $L^*a^*b^*$) → *Letterbox Resize* $224 \times 224$ tanpa distorsi rasio aspek.
- **Anti Data-Leakage Splitting:** Pembagian data *Train (70%) / Val (15%) / Test (15%)* dilakukan berdasarkan **ID foto sumber** (*grouped & stratified split*) agar variasi augmentasi dari foto yang sama tidak bocor antar-*split*.
- **99 Fitur Citra Handcrafted (PCD Klasik):**
  - **59 Fitur Warna:** Statistik (*mean, std, skewness*) pada kanal RGB, HSV, dan CIE $L^*a^*b^*$, statistik sirkular khusus untuk sudut *Hue* ($\cos\theta, \sin\theta$, dan panjang resultan), serta histogram ter-normalisasi H, S, V.
  - **40 Fitur Tekstur:** *Gray-Level Co-occurrence Matrix* (**GLCM** — *contrast, dissimilarity, homogeneity, energy, correlation, ASM* pada $d \in \{1, 3\}$ rata-rata 4 sudut) dan histogram **LBP** *uniform* ($P=8, R=1$ dan $P=16, R=2$).
- **Dual Deployment Ready:**
  - 🌐 **Streamlit Web App** (`app.py`) untuk demo interaktif lewat *browser* (mendukung *upload* file & kamera).
  - ⚡ **FastAPI REST Backend** (`api.py`) untuk melayani *request* prediksi dari aplikasi Mobile.

---

## 📊 Hasil Evaluasi Model

Berdasarkan eksperimen pada dataset [Meat Freshness Image Dataset (Kaggle)](https://www.kaggle.com/datasets/vinayakshanawad/meat-freshness-image-dataset):

### 1. Perbandingan Classifier
| Model | Val Macro-F1 | Test Accuracy | Test Macro-F1 | Parameter Terbaik |
| :--- | :---: | :---: | :---: | :--- |
| **KNN (Terpilih)** | **0.9806** | **97.35%** | **0.9757** | `n_neighbors=3, weights='uniform'` |
| **SVM (RBF)** | 0.9751 | 97.35% | 0.9757 | `C=1, gamma='scale'` |
| **Logistic Regression** | 0.9566 | 94.12% | 0.9460 | `C=10` |
| **Random Forest** | 0.9545 | 97.65% | 0.9784 | `n_estimators=300, max_depth=None` |

### 2. Studi Ablasi Fitur (menggunakan KNN)
| Kelompok Fitur | Jumlah Fitur | Val Macro-F1 | Test Accuracy | Test Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| Hanya Fitur Warna | 59 | 0.9701 | 95.29% | 0.9558 |
| Hanya Fitur Tekstur | 40 | 0.8677 | 85.29% | 0.8611 |
| **Gabungan (Warna + Tekstur)** | **99** | **0.9806** | **97.35%** | **0.9757** |

---

## 📁 Struktur Direktori

```text
├── app.py                        # Aplikasi Web Streamlit
├── api.py                        # REST API Backend (FastAPI) untuk aplikasi Mobile
├── pcd_pipeline.py               # Modul inti preprocessing + ekstraksi fitur + inferensi
├── preproPCD2_fixed.ipynb        # Notebook tahapan preprocessing, visualisasi, & splitting
├── modelingPCD.ipynb             # Notebook ekstraksi fitur, analisis ANOVA, training, & evaluasi
├── model/
│   ├── model_pcd.joblib          # Model terbaik tersimpan (Pipeline StandardScaler + Classifier)
│   ├── hasil_perbandingan_model.csv
│   └── hasil_ablation_fitur.csv
├── requirements.txt              # Daftar dependensi Python
└── .gitignore                    # Konfigurasi pengabaian file besar/sementara untuk Git
```

---

## 🚀 Cara Menjalankan Proyek

### 1. Persiapan Environment
Pastikan menggunakan **Python 3.11 – 3.13**, lalu pasang seluruh dependensi:
```bash
pip install -r requirements.txt
```

### 2. Menjalankan Web App (Streamlit)
```bash
streamlit run app.py
```
Akses aplikasi melalui *browser* di `http://localhost:8501`.

### 3. Menjalankan REST API untuk Aplikasi Mobile (FastAPI)
```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```
- **Swagger UI (Dokumentasi & Uji Coba Interaktif):** `http://localhost:8000/docs`
- **Health Check:** `GET http://localhost:8000/health`
- **Prediksi Gambar:** `POST http://localhost:8000/predict` (`multipart/form-data`, field `file`)

#### Contoh Response JSON (`POST /predict`)
```json
{
  "status": "success",
  "filename": "sample_meat.jpg",
  "prediction": {
    "label": "FRESH",
    "nama_lokal": "Segar",
    "deskripsi": "Daging berwarna merah cerah dan tampak layak konsumsi.",
    "confidence": 1.0,
    "probabilities": {
      "FRESH": 1.0,
      "HALF-FRESH": 0.0,
      "SPOILED": 0.0
    }
  },
  "model_name": "KNN"
}
```
> **Tips Integrasi Mobile:**
> - Pada **Android Emulator**, gunakan URL `http://10.0.2.2:8000/predict`.
> - Pada **Perangkat Fisik (HP)**, hubungkan HP dan laptop ke jaringan Wi-Fi yang sama, lalu gunakan alamat IPv4 laptop Anda (contoh: `http://192.168.1.x:8000/predict`).
> - Tambahkan query `?include_preprocessed=true` jika ingin menampilkan citra hasil *preprocessing* ($224 \times 224$) dalam format `base64` PNG di layar HP.

---

## ⚠️ Catatan
Hasil klasifikasi sistem ini ditujukan sebagai alat bantu pembelajaran dan penyaringan awal berbasis citra visual, bukan pengganti uji laboratorium atau pemeriksaan kelayakan pangan resmi.

