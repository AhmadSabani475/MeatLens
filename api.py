"""REST API Backend Deteksi Kesegaran Daging untuk Aplikasi Mobile.

Jalankan lokal (bisa diakses dari Emulator & HP di Wi-Fi yang sama):
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload

Dokumentasi interaktif (Swagger UI):
    http://localhost:8000/docs
"""
import base64
import io
import os
from contextlib import asynccontextmanager

import cv2
import joblib
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps

from pcd_pipeline import prediksi

BASE_DIR = os.path.dirname(__file__)
MODEL_CANDIDATES = [
    os.path.join(BASE_DIR, "model", "model_pcd.joblib"),
    os.path.join(BASE_DIR, "model_pcd.joblib"),
]
MAX_UPLOAD_BYTES = 15 * 1024 * 1024     # batas ukuran file 15 MB
MAX_UPLOAD_PIXELS = 40_000_000          # batas resolusi gambar

INFO_KELAS = {
    "FRESH": {
        "nama": "Segar",
        "deskripsi": "Daging berwarna merah cerah dan tampak layak konsumsi.",
    },
    "HALF-FRESH": {
        "nama": "Setengah segar",
        "deskripsi": "Warna mulai memudar/kecokelatan. Sebaiknya segera diolah.",
    },
    "SPOILED": {
        "nama": "Busuk",
        "deskripsi": "Warna kusam/keabuan. Tidak disarankan untuk dikonsumsi.",
    },
}

state = {}


def cari_model_path() -> str:
    for p in MODEL_CANDIDATES:
        if os.path.exists(p):
            return p
    return MODEL_CANDIDATES[0]


def get_paket():
    """Muat model satu kali (lazy-load), aman dipakai baik dari uvicorn langsung maupun saat di-mount ke Gradio."""
    if "paket" not in state:
        model_path = cari_model_path()
        if not os.path.exists(model_path):
            raise RuntimeError(f"Model tidak ditemukan di {MODEL_CANDIDATES}. Pastikan model_pcd.joblib sudah di-upload.")
        state["paket"] = joblib.load(model_path)
    return state["paket"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_paket()
    yield
    state.clear()


app = FastAPI(
    title="API Deteksi Kesegaran Daging (PCD)",
    description="Endpoint REST API untuk prediksi kesegaran daging (FRESH, HALF-FRESH, SPOILED) dari aplikasi mobile.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def baca_bytes_gambar(raw_bytes: bytes) -> np.ndarray:
    """Konversi bytes file gambar -> RGB uint8 numpy array (orientasi EXIF kamera HP dikoreksi)."""
    if len(raw_bytes) == 0:
        raise ValueError("File gambar kosong.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("Ukuran file terlalu besar (maksimal 15 MB).")
    try:
        img = Image.open(io.BytesIO(raw_bytes))
    except Exception as e:
        raise ValueError("Format file bukan gambar yang valid.") from e

    if img.width * img.height > MAX_UPLOAD_PIXELS:
        raise ValueError("Resolusi gambar terlalu besar.")
    img = ImageOps.exif_transpose(img).convert("RGB")
    return np.array(img)


def encode_png_base64(img_rgb: np.ndarray) -> str:
    """Encode array RGB uint8 menjadi string base64 PNG."""
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Gagal mengenkode gambar hasil preprocessing.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


@app.get("/")
def root():
    paket = get_paket()
    return {
        "status": "ok",
        "service": "API Deteksi Kesegaran Daging (PCD)",
        "model": paket.get("model_name"),
        "classes": paket.get("kelas", ["FRESH", "HALF-FRESH", "SPOILED"]),
    }


@app.get("/health")
def health():
    paket = get_paket()
    return {"status": "healthy", "model_loaded": True, "model": paket.get("model_name")}


@app.post("/predict")
async def predict_image(
    file: UploadFile = File(..., description="File foto daging (JPG/PNG/WEBP)"),
    include_preprocessed: bool = Query(
        False,
        description="Set true jika aplikasi mobile ingin menerima gambar hasil preprocessing (base64 PNG)",
    ),
):
    raw_bytes = await file.read()
    try:
        img_rgb = baca_bytes_gambar(raw_bytes)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    paket = get_paket()
    label, proba, pre = prediksi(img_rgb, paket)
    info = INFO_KELAS.get(label, {"nama": label, "deskripsi": ""})
    confidence = float(proba.get(label, 1.0)) if proba else None

    respons = {
        "status": "success",
        "filename": file.filename,
        "prediction": {
            "label": label,
            "nama_lokal": info["nama"],
            "deskripsi": info["deskripsi"],
            "confidence": confidence,
            "probabilities": proba,
        },
        "model_name": paket.get("model_name"),
    }

    if include_preprocessed:
        respons["preprocessed_image_base64"] = encode_png_base64(pre)

    return respons

