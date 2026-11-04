"""Entrypoint Hugging Face Spaces (SDK Gradio / ZeroGPU) + REST API Mobile (FastAPI)."""
import time
import gradio as gr
import numpy as np
from fastapi import APIRouter
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import JSONResponse
from PIL import Image

try:
    import spaces
    gpu_decorator = spaces.GPU
except ImportError:
    def gpu_decorator(fn):
        return fn

from api import INFO_KELAS, app as fastapi_app, get_paket, health, predict_image, root
from pcd_pipeline import prediksi


@gpu_decorator
def prediksi_gradio(img_pil):
    if img_pil is None:
        return "Silakan upload gambar terlebih dahulu.", {}, None
    img_rgb = np.array(img_pil.convert("RGB"))
    paket = get_paket()
    label, proba, pre = prediksi(img_rgb, paket)
    info = INFO_KELAS.get(label, {"nama": label, "deskripsi": ""})
    ringkasan = f"### Hasil: **{label}** ({info['nama']})\n{info['deskripsi']}"
    return ringkasan, proba, pre


# Buat router khusus untuk REST API Mobile kita
mobile_router = APIRouter()
mobile_router.add_api_route("/health", health, methods=["GET"], tags=["MeatLens API"])
mobile_router.add_api_route("/api/health", health, methods=["GET"], tags=["MeatLens API"])
mobile_router.add_api_route("/predict", predict_image, methods=["POST"], tags=["MeatLens API"])
mobile_router.add_api_route("/api/predict", predict_image, methods=["POST"], tags=["MeatLens API"])
mobile_router.add_api_route("/api", root, methods=["GET"], tags=["MeatLens API"])


@mobile_router.get("/meatlens-openapi.json", include_in_schema=False)
def custom_openapi():
    return JSONResponse(fastapi_app.openapi())


@mobile_router.get("/docs", include_in_schema=False)
@mobile_router.get("/api/docs", include_in_schema=False)
def custom_swagger_ui():
    return get_swagger_ui_html(
        openapi_url="/meatlens-openapi.json",
        title="MeatLens REST API - Swagger UI",
    )


with gr.Blocks(title="MeatLens — Deteksi Kesegaran Daging (PCD)") as demo:
    gr.Markdown(
        "# 🥩 MeatLens — Deteksi Kesegaran Daging (PCD)\n"
        "Upload foto daging untuk melihat hasil klasifikasi (**FRESH**, **HALF-FRESH**, **SPOILED**) "
        "beserta citra setelah *preprocessing* (Gaussian Blur + CLAHE $L^*a^*b^*$ + Letterbox $224\\times224$).\n\n"
        "📱 **Untuk Aplikasi Mobile (REST API):**\n"
        "- Endpoint Prediksi: `POST /predict` atau `POST /api/predict` (`multipart/form-data`, field `file`)\n"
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

    btn.click(fn=prediksi_gradio, inputs=inp, outputs=[out_md, out_label, out_pre], api_name=False)

if __name__ == "__main__":
    app, _, _ = demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        ssr_mode=False,
        show_api=False,
        prevent_thread_lock=True,
    )

    # PENTING: Sisipkan rute API kita di indeks 0 (PALING DEPAN) sebelum catch-all route `/{path:path}` milik Gradio!
    for route in reversed(mobile_router.routes):
        app.router.routes.insert(0, route)

    while True:
        time.sleep(3600)
