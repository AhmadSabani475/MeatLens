"""Entrypoint Hugging Face Spaces (SDK Gradio) + REST API Mobile (FastAPI).

File ini otomatis:
1. Menjalankan UI Web Gradio di halaman utama Space (/).
2. Menjalankan endpoint FastAPI (`POST /predict`, `GET /health`, `GET /docs`) di server yang sama
   agar aplikasi Mobile (Flutter/Android/React Native) bisa langsung menembak API gratis di Hugging Face!
"""
import gradio as gr
import numpy as np
from PIL import Image

from api import INFO_KELAS, app as fastapi_app, get_paket
from pcd_pipeline import prediksi


def prediksi_gradio(img_pil: Image.Image):
    if img_pil is None:
        return "Silakan upload gambar terlebih dahulu.", {}, None
    img_rgb = np.array(img_pil.convert("RGB"))
    paket = get_paket()
    label, proba, pre = prediksi(img_rgb, paket)
    info = INFO_KELAS.get(label, {"nama": label, "deskripsi": ""})
    ringkasan = f"### Hasil: **{label}** ({info['nama']})\n{info['deskripsi']}"
    return ringkasan, proba, pre


with gr.Blocks(title="MeatLens — Deteksi Kesegaran Daging (PCD)") as demo:
    gr.Markdown(
        "# 🥩 MeatLens — Deteksi Kesegaran Daging (PCD)\n"
        "Upload foto daging untuk melihat hasil klasifikasi (**FRESH**, **HALF-FRESH**, **SPOILED**) "
        "beserta citra setelah *preprocessing* (Gaussian Blur + CLAHE $L^*a^*b^*$ + Letterbox $224\\times224$).\n\n"
        "📱 **Untuk Aplikasi Mobile (REST API):**\n"
        "- Endpoint Prediksi: `POST /predict` (`multipart/form-data`, field `file`)\n"
        "- Dokumentasi Swagger UI: [Buka `/docs`](/docs) | Health Check: [Buka `/health`](/health)"
    )

    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Upload / Kamera Foto Daging")
            btn = gr.Button("🔍 Analisis Kesegaran", variant="primary")
        with gr.Column():
            out_md = gr.Markdown(label="Status Kesegaran")
            out_label = gr.Label(num_top_classes=3, label="Probabilitas Kelas")
            out_pre = gr.Image(label="Hasil Preprocessing (224×224)")

    btn.click(fn=prediksi_gradio, inputs=inp, outputs=[out_md, out_label, out_pre])


# Tempelkan route FastAPI (/predict, /health, /docs) langsung ke server internal Gradio
for route in fastapi_app.routes:
    if getattr(route, "path", None) in ("/predict", "/health"):
        demo.app.routes.insert(0, route)

# Mount juga di /api sebagai alternatif (mis. /api/predict dan /api/docs)
demo.app.mount("/api", fastapi_app)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)

