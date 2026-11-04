"""Pipeline preprocessing + ekstraksi fitur untuk deployment.

HARUS identik dengan:
- preproPCD2_fixed.ipynb (USE_CLAHE=True, USE_SEGMENTATION=False)
- modelingPCD.ipynb (fungsi ekstrak_fitur)
Jika salah satu notebook diubah, ubah juga file ini lalu latih ulang model.
"""
import cv2
import numpy as np
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

# ---- Konfigurasi preprocessing (sama dengan preproPCD2_fixed.ipynb) ----
MAX_SIDE = 512
IMG_SIZE = 224

# ---- Konfigurasi fitur (sama dengan modelingPCD.ipynb) ----
HIST_BINS = {"H": (16, 180), "S": (8, 256), "V": (8, 256)}
GLCM_LEVELS = 64
GLCM_DIST = [1, 3]
GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
LBP_CFG = [(8, 1), (16, 2)]


# =========================== PREPROCESSING ===========================
def batasi_ukuran(img, max_side=MAX_SIDE):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def denoise_image(img, ksize=5):
    return cv2.GaussianBlur(img, (ksize, ksize), 0)


def apply_clahe_lab(img, clip_limit=2.0, grid=(8, 8)):
    l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_RGB2LAB))
    cl = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid).apply(l)
    return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2RGB)


def resize_letterbox(img, size=IMG_SIZE):
    h, w = img.shape[:2]
    s = size / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    canvas = np.zeros((size, size) + img.shape[2:], dtype=img.dtype)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas


def preprocess(img_rgb):
    """Gambar RGB mentah -> citra 224x224 RGB siap ekstraksi fitur."""
    img = batasi_ukuran(img_rgb)
    img = denoise_image(img)
    img = apply_clahe_lab(img)
    return resize_letterbox(img)


# ========================= EKSTRAKSI FITUR ==========================
def _stat(v):
    s = skew(v) if v.std() > 1e-6 else 0.0
    return [float(v.mean()), float(v.std()), float(np.nan_to_num(s))]


def fitur_warna(img, mask):
    feats, names = [], []
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    for ruang, im, chs in [("RGB", img, "RGB"), ("HSV", hsv, "HSV"), ("Lab", lab, "Lab")]:
        for i, c in enumerate(chs):
            if ruang == "HSV" and c == "H":
                continue
            feats += _stat(im[..., i][mask].astype(np.float32))
            names += [f"{ruang}_{c}_{s}" for s in ("mean", "std", "skew")]

    ang = hsv[..., 0][mask].astype(np.float32) * (2 * np.pi / 180.0)
    c_mean, s_mean = float(np.cos(ang).mean()), float(np.sin(ang).mean())
    feats += [c_mean, s_mean, float(np.hypot(c_mean, s_mean))]
    names += ["HSV_H_cos_mean", "HSV_H_sin_mean", "HSV_H_resultant"]

    m8 = mask.astype(np.uint8)
    for i, (c, (bins, rng)) in enumerate(HIST_BINS.items()):
        h = cv2.calcHist([hsv], [i], m8, [bins], [0, rng]).ravel()
        feats += list(h / max(h.sum(), 1))
        names += [f"hist_{c}_{j}" for j in range(bins)]
    return feats, names


def fitur_tekstur(gray):
    feats, names = [], []
    q = (gray.astype(np.uint16) * GLCM_LEVELS // 256).astype(np.uint8)
    glcm = graycomatrix(q, distances=GLCM_DIST, angles=GLCM_ANGLES,
                        levels=GLCM_LEVELS, symmetric=True, normed=True)
    for p in GLCM_PROPS:
        val = graycoprops(glcm, p).mean(axis=1)
        for d, v in zip(GLCM_DIST, val):
            feats.append(float(v))
            names.append(f"GLCM_{p}_d{d}")
    for P, R in LBP_CFG:
        lbp = local_binary_pattern(gray, P, R, method="uniform")
        h, _ = np.histogram(lbp, bins=P + 2, range=(0, P + 2), density=True)
        feats += list(h)
        names += [f"LBP_P{P}R{R}_{j}" for j in range(P + 2)]
    return feats, names


def ekstrak_fitur(img_rgb):
    """Citra hasil preprocessing -> (vektor fitur float32, nama fitur)."""
    mask = img_rgb.max(axis=2) > 0
    if mask.sum() < 100:
        mask = np.ones(mask.shape, bool)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    fw, nw = fitur_warna(img_rgb, mask)
    ft, nt = fitur_tekstur(gray)
    return np.array(fw + ft, np.float32), nw + nt


# ============================ PREDIKSI ==============================
def prediksi(img_rgb, paket):
    """Gambar RGB mentah -> (label, {kelas: probabilitas}, citra_preprocessed)."""
    model = paket["model"]
    pre = preprocess(img_rgb)
    fitur, names = ekstrak_fitur(pre)
    if list(names) != list(paket["feature_names"]):
        raise ValueError("Fitur tidak cocok dengan model. Latih ulang model atau samakan pcd_pipeline.py.")
    x = fitur.reshape(1, -1)
    label = model.predict(x)[0]
    proba = {}
    if hasattr(model, "predict_proba"):
        proba = dict(zip(model.classes_, model.predict_proba(x)[0].tolist()))
    return label, proba, pre

