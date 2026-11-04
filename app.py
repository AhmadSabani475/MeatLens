"""Aplikasi web deteksi kesegaran daging (PCD klasik).

Jalankan lokal:  streamlit run app.py
"""
import os

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from pcd_pipeline import prediksi

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "model_pcd.joblib")
MAX_UPLOAD_PIXELS = 40_000_000          # tolak gambar raksasa (anti kehabisan memori)

INFO_KELAS = {
    "FRESH": ("🟢", "Segar", "Daging berwarna merah cerah dan tampak layak konsumsi."),
    "HALF-FRESH": ("🟡", "Setengah segar", "Warna mulai memudar/kecokelatan. Sebaiknya segera diolah."),
    "SPOILED": ("🔴", "Busuk", "Warna kusam/keabuan. Tidak disarankan untuk dikonsumsi."),
}

st.set_page_config(page_title="Deteksi Kesegaran Daging", page_icon="🥩", layout="centered")


@st.cache_resource
def muat_model():
    return joblib.load(MODEL_PATH)


def baca_gambar(file):
    """File upload -> array RGB uint8 (orientasi EXIF dikoreksi)."""
    img = Image.open(file)
    if img.width * img.height > MAX_UPLOAD_PIXELS:
        raise ValueError("Resolusi gambar terlalu besar.")
    img = ImageOps.exif_transpose(img).convert("RGB")
    return np.array(img)


st.title("🥩 Deteksi Kesegaran Daging")
st.caption("Pengolahan Citra Digital: Gaussian blur → CLAHE (L*a*b*) → fitur warna & tekstur (GLCM, LBP) → classifier")

if not os.path.exists(MODEL_PATH):
    st.error(f"Model tidak ditemukan di `{MODEL_PATH}`. Jalankan modelingPCD.ipynb terlebih dahulu.")
    st.stop()

paket = muat_model()

sumber = st.radio("Sumber gambar", ["Upload file", "Kamera"], horizontal=True)
file = (st.file_uploader("Pilih foto daging", type=["jpg", "jpeg", "png", "bmp", "webp"])
        if sumber == "Upload file" else st.camera_input("Ambil foto daging"))

if file is not None:
    try:
        img = baca_gambar(file)
    except Exception as e:
        st.error(f"Gagal membaca gambar: {e}")
        st.stop()

    with st.spinner("Memproses..."):
        label, proba, pre = prediksi(img, paket)

    ikon, nama, deskripsi = INFO_KELAS.get(label, ("", label, ""))
    st.subheader(f"{ikon} Hasil: **{label}** ({nama})")
    st.write(deskripsi)

    col1, col2 = st.columns(2)
    col1.image(img, caption="Gambar asli", width="stretch")
    col2.image(pre, caption="Setelah preprocessing (224×224)", width="stretch")

    if proba:
        df = pd.DataFrame({"Kelas": list(proba), "Probabilitas": list(proba.values())}).set_index("Kelas")
        st.bar_chart(df)

    st.caption(f"Model: {paket.get('model_name', '-')}. Hasil hanya sebagai alat bantu, "
               "bukan pengganti pemeriksaan kelayakan pangan.")
else:
    st.info("Upload foto close-up daging (tanpa banyak latar) untuk hasil terbaik.")
