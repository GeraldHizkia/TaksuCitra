"""
processing/match_database.py
============================
Implementasi Bab 14: Pencocokan Citra ke Database (1-ke-N) & Ambang Batas Optimal.
Mencakup:
1. Tahap Luring (Offline Feature Extraction & Indexing):
   - Segmentasi objek foreground otomatis (masking latar belakang).
   - Pra-ekstraksi representasi: Multimodal 40D (Warna + Tekstur + Bentuk),
     Multimodal 55D, Color Histogram HSV, Tekstur LBP+GLCM, Hu Moments,
     Deep Embedding, ORB, dan SIFT.
   - Cache indeks fitur terstruktur (feature_index.pkl) untuk query real-time.
2. Evaluasi Ilmiah Ambang Batas (Pairwise All-Database N*(N-1)/2):
   - Pemisahan pasangan Intra-Class (sejenis) vs Inter-Class (beda jenis).
   - Kurva FAR (False Acceptance Rate) vs FRR (False Rejection Rate).
   - Titik optimal Equal Error Rate (EER / Garis Tengah T*).
   - Kurva ROC (Receiver Operating Characteristic), AUC, dan Titik Optimal Youden's J.
3. Tahap Daring (Online Query Matching 1-ke-N):
   - Normalisasi Query (128x128) -> Segmentasi Objek -> Ekstraksi Vektor Fitur ->
     Pencocokan 1-ke-N -> Evaluasi Ambang Batas & Keputusan (MATCH vs NO-MATCH).
"""

import os
import re
import time
import pickle
import io
import base64
import numpy as np
import cv2
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from processing.match_viz import (
    DEFAULTS, create_step, bgr_to_b64, fig_to_b64, style_dark_axes, draw_side_by_side
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_IMAGES_DIR = os.path.join(BASE_DIR, "static", "db_images")
INDEX_CACHE_PATH = os.path.join(DB_IMAGES_DIR, "feature_index.pkl")
INDEX_SCHEMA_VERSION = 2


def decode_b64_to_bgr(b64_string: str) -> np.ndarray:
    """Mengubah string base64 / data URL citra menjadi format OpenCV BGR."""
    if not b64_string:
        return None
    if "," in b64_string:
        b64_string = b64_string.split(",")[1]
    img_bytes = base64.b64decode(b64_string)
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    rgb = np.array(pil_img)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def infer_category(filename: str, explicit_category: str = None) -> str:
    """Menentukan kategori/kelas citra dari subfolder atau pola nama file."""
    if explicit_category:
        cat = str(explicit_category).strip()
        if cat:
            return cat

    norm_path = filename.replace("\\", "/")
    if "/" in norm_path:
        parts = [p for p in norm_path.split("/") if p]
        if len(parts) >= 2:
            # Gunakan folder langsung di atas nama file (atau folder kategori)
            return parts[-2]

    stem = os.path.splitext(os.path.basename(norm_path))[0].lower()
    if stem.startswith("db_taksu"):
        return "logo_taksu"
    if stem.startswith("db_texture_grid"):
        return "pola_grid"
    if stem.startswith("db_pattern_radial"):
        return "pola_radial"
    if stem.startswith("db_pattern_stars"):
        return "pola_bintang"
    if stem.startswith("db_pattern_blocks"):
        return "pola_blok"
    if stem.startswith("sample"):
        return "sampel_umum"

    # Hapus sufiks numerik seperti _01, _12, -1
    cleaned = re.sub(r"[_-]?\d+$", "", stem)
    return cleaned if cleaned else stem


# =============================================================================
# TAHAP 1 & 2 PIPELINE: NORMALISASI & SEGMENTASI OBJEK FOREGROUND
# =============================================================================

def segment_foreground_mask(img_bgr: np.ndarray, size: int = 128):
    """
    Melakukan normalisasi ukuran (128x128) dan segmentasi objek foreground otomatis
    dari latar belakang studio (terang atau gelap) dengan pembersihan morfologi.
    """
    norm_bgr = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Estimasi warna latar belakang dari bingkai tepi citra (8 piksel)
    border = 8
    top = lab[:border, :, :].reshape(-1, 3)
    bot = lab[-border:, :, :].reshape(-1, 3)
    left = lab[:, :border, :].reshape(-1, 3)
    right = lab[:, -border:, :].reshape(-1, 3)
    border_pixels = np.vstack([top, bot, left, right])
    bg_median = np.median(border_pixels, axis=0)
    bg_std = float(np.mean(np.std(border_pixels, axis=0)))

    # Jarak warna terhadap latar belakang di ruang Lab
    dist_map = np.linalg.norm(lab - bg_median[None, None, :], axis=2)
    dist_u8 = np.clip((dist_map / (dist_map.max() + 1e-6)) * 255.0, 0, 255).astype(np.uint8)

    if bg_std < 18.0:
        # Latar belakang relatif seragam: gunakan Otsu pada peta jarak warna
        _, mask = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Pastikan tepi mayoritas dianggap latar (0)
        border_mask_vals = np.concatenate([
            mask[:4, :].ravel(), mask[-4:, :].ravel(),
            mask[:, :4].ravel(), mask[:, -4:].ravel()
        ])
        if np.mean(border_mask_vals > 0) > 0.65:
            mask = cv2.bitwise_not(mask)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    else:
        # Citra bertekstur penuh (grid/pola): gunakan seluruh bidang citra
        mask = np.full((size, size), 255, dtype=np.uint8)

    fg_ratio = float(np.mean(mask > 0))
    if fg_ratio < 0.05 or fg_ratio > 0.96:
        mask = np.full((size, size), 255, dtype=np.uint8)
        fg_ratio = 1.0

    # Citra objek tersegmentasi (latar belakang dimasking gelap transparan-style)
    segmented_bgr = np.full_like(norm_bgr, 18)
    fg_bool = mask > 0
    segmented_bgr[fg_bool] = norm_bgr[fg_bool]

    # Tambahkan kontur tipis hijau pada batas objek di visualisasi segmentasi
    vis_seg = segmented_bgr.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours and fg_ratio < 0.99:
        cv2.drawContours(vis_seg, contours, -1, (80, 220, 120), 2)

    return norm_bgr, mask, vis_seg, round(fg_ratio * 100.0, 1)


# =============================================================================
# HELPER EKSTRAKSI FITUR MULTI-MODAL & LOKAL
# =============================================================================

def _compute_lbp_hist(gray: np.ndarray, mask: np.ndarray, n_bins: int = 12) -> np.ndarray:
    """Menghitung histogram LBP 8-tetangga terkuantisasi secara cepat dengan NumPy."""
    g = gray.astype(np.int16)
    center = g[1:-1, 1:-1]
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    lbp = np.zeros_like(center, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(offsets):
        nbr = g[1 + dy:g.shape[0] - 1 + dy, 1 + dx:g.shape[1] - 1 + dx]
        lbp |= ((nbr >= center).astype(np.uint8) << bit)

    sub_mask = mask[1:-1, 1:-1] > 0
    vals = lbp[sub_mask] if np.any(sub_mask) else lbp.ravel()
    hist, _ = np.histogram(vals, bins=n_bins, range=(0, 256))
    hist = hist.astype(np.float32)
    return hist / (np.sum(hist) + 1e-8)


def _compute_glcm_like_stats(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Menghitung 4 statistik tekstur tingkat-keabuan (kontras, homogenitas, energi, gradien)."""
    g = gray.astype(np.float32) / 255.0
    sub_mask = (mask[:, :-1] > 0) & (mask[:, 1:] > 0)
    diff_h = np.abs(g[:, 1:] - g[:, :-1])
    diff_v = np.abs(g[1:, :] - g[:-1, :])
    vals_h = diff_h[sub_mask] if np.any(sub_mask) else diff_h.ravel()

    contrast = float(np.mean(vals_h ** 2))
    dissimilarity = float(np.mean(vals_h))
    homogeneity = float(np.mean(1.0 / (1.0 + vals_h)))
    # Energi gradien lokal
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    m_mask = mask > 0
    grad_energy = float(np.mean(mag[m_mask])) if np.any(m_mask) else float(np.mean(mag))
    vec = np.array([contrast * 4.0, dissimilarity * 2.5, homogeneity, grad_energy], dtype=np.float32)
    return vec / (np.linalg.norm(vec) + 1e-8)


def _compute_shape_features(mask: np.ndarray, gray: np.ndarray, include_extra_geom: bool = False) -> np.ndarray:
    """Menghitung 7 Hu Moments (log-stabil) + deskriptor geometri kontur."""
    target = mask if np.mean(mask > 0) < 0.95 else gray
    moments = cv2.moments(target)
    hu = cv2.HuMoments(moments).flatten()
    log_hu = np.abs(-np.sign(hu) * np.log10(np.abs(hu) + 1e-12))
    hu_scaled = np.clip(log_hu / 16.0, 0.0, 1.0).astype(np.float32)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(largest))
        perim = float(cv2.arcLength(largest, True))
        circularity = float(np.clip((4.0 * np.pi * area) / (perim ** 2 + 1e-6), 0.0, 1.0))
        x, y, bw, bh = cv2.boundingRect(largest)
        extent = float(np.clip(area / (bw * bh + 1e-6), 0.0, 1.0))
        aspect = float(np.clip(min(bw, bh) / (max(bw, bh) + 1e-6), 0.0, 1.0))
        hull = cv2.convexHull(largest)
        hull_area = float(cv2.contourArea(hull))
        solidity = float(np.clip(area / (hull_area + 1e-6), 0.0, 1.0))
    else:
        circularity, extent, aspect, solidity = 0.5, 0.5, 1.0, 1.0

    if include_extra_geom:
        vec = np.concatenate([hu_scaled, np.array([circularity, solidity, extent, aspect], dtype=np.float32)])
    else:
        vec = np.concatenate([hu_scaled, np.array([circularity], dtype=np.float32)])
    return vec / (np.linalg.norm(vec) + 1e-8)


def _compute_hsv_hist(norm_bgr: np.ndarray, mask: np.ndarray, bins=(8, 4, 4)) -> np.ndarray:
    """Histogram HSV terpisah (H, S, V) di dalam mask objek foreground."""
    hsv = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv], [0], mask, [bins[0]], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], mask, [bins[1]], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], mask, [bins[2]], [0, 256]).flatten()
    vec = np.concatenate([
        h_hist / (np.sum(h_hist) + 1e-8) * 1.4,
        s_hist / (np.sum(s_hist) + 1e-8) * 0.9,
        v_hist / (np.sum(v_hist) + 1e-8) * 0.7,
    ]).astype(np.float32)
    return vec / (np.linalg.norm(vec) + 1e-8)


def extract_image_features(img_bgr: np.ndarray, method: str = "multimodal_40d", n_features: int = 500):
    """
    Mengekstrak representasi numerik dari satu citra:
    - multimodal_40d: 16D Warna (HSV) + 16D Tekstur (12 LBP + 4 GLCM) + 8D Bentuk (7 Hu + Circularity)
    - multimodal_55d: 24D Warna (HSV) + 20D Tekstur (16 LBP + 4 GLCM) + 11D Bentuk (7 Hu + 4 Geometri)
    - color_hist: 24D HSV Histogram di dalam mask objek
    - texture_lbp: 20D Tekstur (16 LBP + 4 GLCM)
    - hu_moments: 11D Hu Moments + Geometri kontur
    - deep_embedding: 134D Multi-scale spatial orientation + HSV stats
    - orb: keypoints & 256-bit binary descriptors
    - sift: keypoints & 128D float descriptors
    """
    norm_bgr, mask, _, fg_ratio = segment_foreground_mask(img_bgr, size=128)
    gray = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2GRAY)
    m = method.lower()

    if m == "multimodal_40d":
        c_vec = _compute_hsv_hist(norm_bgr, mask, bins=(8, 4, 4))       # 16D
        lbp_vec = _compute_lbp_hist(gray, mask, n_bins=12)              # 12D
        glcm_vec = _compute_glcm_like_stats(gray, mask)                 # 4D
        t_vec = np.concatenate([lbp_vec * 0.75, glcm_vec * 0.25])
        t_vec = t_vec / (np.linalg.norm(t_vec) + 1e-8)                  # 16D
        s_vec = _compute_shape_features(mask, gray, include_extra_geom=False)  # 8D

        vec = np.concatenate([c_vec * 0.50, t_vec * 0.30, s_vec * 0.20]).astype(np.float32)
        vec = vec / (np.linalg.norm(vec) + 1e-9)
        return {
            "vector": vec,
            "dim": 40,
            "fg_ratio": fg_ratio,
            "blocks": {"warna": 16, "tekstur": 16, "bentuk": 8}
        }

    elif m == "multimodal_55d":
        c_vec = _compute_hsv_hist(norm_bgr, mask, bins=(12, 6, 6))      # 24D
        lbp_vec = _compute_lbp_hist(gray, mask, n_bins=16)              # 16D
        glcm_vec = _compute_glcm_like_stats(gray, mask)                 # 4D
        t_vec = np.concatenate([lbp_vec * 0.75, glcm_vec * 0.25])
        t_vec = t_vec / (np.linalg.norm(t_vec) + 1e-8)                  # 20D
        s_vec = _compute_shape_features(mask, gray, include_extra_geom=True)   # 11D

        vec = np.concatenate([c_vec * 0.50, t_vec * 0.30, s_vec * 0.20]).astype(np.float32)
        vec = vec / (np.linalg.norm(vec) + 1e-9)
        return {
            "vector": vec,
            "dim": 55,
            "fg_ratio": fg_ratio,
            "blocks": {"warna": 24, "tekstur": 20, "bentuk": 11}
        }

    elif m == "color_hist":
        vec = _compute_hsv_hist(norm_bgr, mask, bins=(12, 6, 6))
        return {"vector": vec, "dim": len(vec), "fg_ratio": fg_ratio}

    elif m == "texture_lbp":
        lbp_vec = _compute_lbp_hist(gray, mask, n_bins=16)
        glcm_vec = _compute_glcm_like_stats(gray, mask)
        vec = np.concatenate([lbp_vec * 0.75, glcm_vec * 0.25]).astype(np.float32)
        vec = vec / (np.linalg.norm(vec) + 1e-9)
        return {"vector": vec, "dim": len(vec), "fg_ratio": fg_ratio}

    elif m == "hu_moments":
        vec = _compute_shape_features(mask, gray, include_extra_geom=True)
        return {"vector": vec, "dim": len(vec), "fg_ratio": fg_ratio}

    elif m == "deep_embedding":
        resized = gray.astype(np.float32) / 255.0
        gx = cv2.Sobel(resized, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(resized, cv2.CV_32F, 0, 1, ksize=3)
        mag, ang = cv2.cartToPolar(gx, gy)
        blocks_mag = []
        for r in range(4):
            for c in range(4):
                sub_mag = mag[r * 32:(r + 1) * 32, c * 32:(c + 1) * 32]
                sub_ang = ang[r * 32:(r + 1) * 32, c * 32:(c + 1) * 32]
                hist_ang, _ = np.histogram(sub_ang, bins=8, range=(0, 2 * np.pi), weights=sub_mag)
                blocks_mag.append(hist_ang)
        vec_grad = np.concatenate(blocks_mag).astype(np.float32)
        vec_grad = vec_grad / (np.linalg.norm(vec_grad) + 1e-8)

        hsv_small = cv2.resize(cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2HSV), (32, 32)).astype(np.float32) / 255.0
        c_mean = np.mean(hsv_small, axis=(0, 1))
        c_std = np.std(hsv_small, axis=(0, 1))
        vec_col = np.concatenate([c_mean, c_std]).astype(np.float32)
        vec_col = vec_col / (np.linalg.norm(vec_col) + 1e-8)

        vec = np.concatenate([vec_grad * 0.70, vec_col * 0.30]).astype(np.float32)
        vec = vec / (np.linalg.norm(vec) + 1e-9)
        return {"vector": vec, "dim": len(vec), "fg_ratio": fg_ratio}

    elif m == "orb":
        raw_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
        orb = cv2.ORB_create(nfeatures=n_features)
        kp, des = orb.detectAndCompute(raw_gray, None)
        return {"kp_count": len(kp) if kp else 0, "des": des, "is_binary": True, "dim": 256}

    elif m == "sift":
        raw_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
        sift = cv2.SIFT_create(nfeatures=n_features)
        kp, des = sift.detectAndCompute(raw_gray, None)
        return {"kp_count": len(kp) if kp else 0, "des": des, "is_binary": False, "dim": 128}

    else:
        raise ValueError(f"Metode fitur '{method}' tidak didukung.")


# =============================================================================
# TAHAP LURING: OFFLINE FEATURE EXTRACTION & INDEXING (REKURSIF)
# =============================================================================

VECTOR_METHODS = (
    "multimodal_40d", "multimodal_55d", "color_hist",
    "texture_lbp", "hu_moments", "deep_embedding"
)
ALL_METHODS = VECTOR_METHODS + ("orb", "sift")


def _scan_db_image_files():
    """Memindai static/db_images secara rekursif untuk mendukung struktur folder kategori."""
    found = []
    if not os.path.exists(DB_IMAGES_DIR):
        return found
    for root, _, files in os.walk(DB_IMAGES_DIR):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")):
                full_path = os.path.join(root, f)
                rel_path = os.path.relpath(full_path, DB_IMAGES_DIR).replace("\\", "/")
                found.append((rel_path, full_path))
    found.sort(key=lambda x: x[0])
    return found


def build_or_update_image_index(force_rebuild: bool = False) -> dict:
    """
    Mengekstrak dan menyimpan indeks fitur seluruh citra di database (static/db_images).
    Mendukung sub-folder kategori dan cache versi skema.
    """
    t0 = time.time()
    os.makedirs(DB_IMAGES_DIR, exist_ok=True)
    scanned = _scan_db_image_files()
    current_files = [rel for rel, _ in scanned]

    if not force_rebuild and os.path.exists(INDEX_CACHE_PATH):
        try:
            with open(INDEX_CACHE_PATH, "rb") as f:
                cached_data = pickle.load(f)
            if cached_data.get("schema_version") == INDEX_SCHEMA_VERSION:
                cached_files = sorted(list(cached_data.get("items", {}).keys()))
                if current_files == cached_files:
                    return {
                        "ok": True,
                        "status": "cached",
                        "total_items": len(cached_files),
                        "items": cached_data["items"],
                        "elapsed_ms": round((time.time() - t0) * 1000, 2)
                    }
        except Exception:
            pass

    indexed_items = {}
    for rel_path, full_path in scanned:
        img = cv2.imread(full_path)
        if img is None:
            continue

        h, w = img.shape[:2]
        thumb = cv2.resize(img, (110, max(1, int(110 * h / w))))
        thumb_b64 = bgr_to_b64(thumb)
        category = infer_category(rel_path)

        feats = {}
        for m in ALL_METHODS:
            feats[m] = extract_image_features(img, m, n_features=300)

        indexed_items[rel_path] = {
            "filename": rel_path,
            "display_name": os.path.basename(rel_path),
            "category": category,
            "width": w,
            "height": h,
            "thumb_b64": thumb_b64,
            "features": feats
        }

    cache_payload = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "built_at": time.time(),
        "total_items": len(indexed_items),
        "items": indexed_items
    }

    with open(INDEX_CACHE_PATH, "wb") as f:
        pickle.dump(cache_payload, f)

    elapsed = (time.time() - t0) * 1000.0
    return {
        "ok": True,
        "status": "indexed_fresh",
        "total_items": len(indexed_items),
        "items": indexed_items,
        "elapsed_ms": round(elapsed, 2)
    }


def get_database_items_summary() -> dict:
    """Mengembalikan ringkasan seluruh item dan kategori database untuk Tab Koleksi Database."""
    idx_res = build_or_update_image_index(force_rebuild=False)
    items = []
    categories = {}
    for fn, data in idx_res.get("items", {}).items():
        cat = data.get("category") or infer_category(fn)
        categories[cat] = categories.get(cat, 0) + 1
        items.append({
            "filename": fn,
            "display_name": data.get("display_name", os.path.basename(fn)),
            "category": cat,
            "width": data["width"],
            "height": data["height"],
            "thumb_b64": data["thumb_b64"]
        })
    return {
        "items": items,
        "categories": categories,
        "status": idx_res.get("status", "cached"),
        "elapsed_ms": idx_res.get("elapsed_ms", 0)
    }


# =============================================================================
# PERHITUNGAN JARAK & EVALUASI ILMIAH FAR / FRR / EER / ROC / YOUDEN'S J
# =============================================================================

def compute_vector_distance(qv: np.ndarray, dv: np.ndarray, metric: str = "euclidean") -> float:
    """Menghitung jarak ternormalisasi [0, 1] antara dua vektor fitur non-negatif bernorma L2."""
    m = metric.lower()
    if m == "cosine":
        sim = float(np.dot(qv, dv) / (np.linalg.norm(qv) * np.linalg.norm(dv) + 1e-9))
        return float(np.clip(1.0 - sim, 0.0, 1.0))
    elif m == "manhattan":
        qp = np.abs(qv) / (np.sum(np.abs(qv)) + 1e-9)
        dp = np.abs(dv) / (np.sum(np.abs(dv)) + 1e-9)
        return float(np.clip(0.5 * np.sum(np.abs(qp - dp)), 0.0, 1.0))
    elif m == "chebyshev":
        return float(np.clip(np.max(np.abs(qv - dv)), 0.0, 1.0))
    elif m == "bhattacharyya":
        qp = np.maximum(qv, 0.0)
        dp = np.maximum(dv, 0.0)
        qp = qp / (np.sum(qp) + 1e-9)
        dp = dp / (np.sum(dp) + 1e-9)
        bc = float(np.clip(np.sum(np.sqrt(qp * dp)), 0.0, 1.0))
        return float(np.sqrt(max(0.0, 1.0 - bc)))
    else:
        # Euclidean L2 ternormalisasi untuk vektor unit non-negatif: ||u-v||_2 / sqrt(2) in [0, 1]
        d = float(np.linalg.norm(qv - dv)) / np.sqrt(2.0)
        return float(np.clip(d, 0.0, 1.0))


def _pairwise_vector_matrix(X: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    """Menghitung matriks jarak N x N secara cepat menggunakan operasi vektorisasi NumPy."""
    m = metric.lower()
    N = X.shape[0]
    if m == "cosine":
        sim = np.clip(X @ X.T, 0.0, 1.0)
        return np.clip(1.0 - sim, 0.0, 1.0)
    elif m == "euclidean":
        sim = np.clip(X @ X.T, 0.0, 1.0)
        return np.sqrt(np.clip(1.0 - sim, 0.0, 1.0))
    elif m == "bhattacharyya":
        P = np.maximum(X, 0.0)
        P = P / (np.sum(P, axis=1, keepdims=True) + 1e-9)
        P_sqrt = np.sqrt(P)
        bc = np.clip(P_sqrt @ P_sqrt.T, 0.0, 1.0)
        return np.sqrt(np.clip(1.0 - bc, 0.0, 1.0))
    elif m == "manhattan":
        P = np.abs(X) / (np.sum(np.abs(X), axis=1, keepdims=True) + 1e-9)
        D = np.zeros((N, N), dtype=np.float32)
        chunk = 250
        for i in range(0, N, chunk):
            j_end = min(N, i + chunk)
            D[i:j_end, :] = 0.5 * np.sum(np.abs(P[i:j_end, None, :] - P[None, :, :]), axis=2)
        return np.clip(D, 0.0, 1.0)
    elif m == "chebyshev":
        D = np.zeros((N, N), dtype=np.float32)
        chunk = 250
        for i in range(0, N, chunk):
            j_end = min(N, i + chunk)
            D[i:j_end, :] = np.max(np.abs(X[i:j_end, None, :] - X[None, :, :]), axis=2)
        return np.clip(D, 0.0, 1.0)
    else:
        sim = np.clip(X @ X.T, 0.0, 1.0)
        return np.sqrt(np.clip(1.0 - sim, 0.0, 1.0))


def _local_pair_distance(f1: dict, f2: dict, method: str) -> float:
    """Menghitung jarak ternormalisasi [0, 1] untuk descriptor lokal ORB/SIFT."""
    des1 = f1.get("des")
    des2 = f2.get("des")
    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return 1.0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING if method == "orb" else cv2.NORM_L2, crossCheck=False)
    matches = bf.knnMatch(des1, des2, k=2)
    good = [m[0] for m in matches if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    ratio = len(good) / max(1, min(len(des1), len(des2)))
    sim = min(1.0, ratio * 2.5)
    return float(np.clip(1.0 - sim, 0.0, 1.0))


def evaluate_threshold_curves(db_items: dict, method: str = "multimodal_40d", metric: str = "euclidean") -> dict:
    """
    Mengevaluasi seluruh kombinasi pasangan N*(N-1)/2 di database:
    - Memisahkan pasangan Intra-Class (sejenis) & Inter-Class (beda jenis).
    - Menyapu ambang batas T in [0.0, 1.0] untuk kurva FAR, FRR, dan ROC.
    - Menemukan Titik EER (T*) dan Titik Optimal Youden's J.
    """
    keys = sorted(list(db_items.keys()))
    N = len(keys)
    categories = [db_items[k].get("category") or infer_category(k) for k in keys]

    if N < 2:
        return {
            "ok": False,
            "error": "Minimal 2 citra di database diperlukan untuk evaluasi pasangan."
        }

    # Bangun matriks jarak N x N
    if method in VECTOR_METHODS:
        X = np.vstack([db_items[k]["features"][method]["vector"] for k in keys]).astype(np.float32)
        D = _pairwise_vector_matrix(X, metric=metric)
    else:
        # Untuk ORB/SIFT, batasi evaluasi pasangan hingga max 140 sampel representatif jika DB sangat besar
        if N > 140:
            step = max(1, N // 140)
            keys = keys[::step][:140]
            categories = [db_items[k].get("category") or infer_category(k) for k in keys]
            N = len(keys)
        D = np.zeros((N, N), dtype=np.float32)
        feats_list = [db_items[k]["features"][method] for k in keys]
        for i in range(N):
            for j in range(i + 1, N):
                d_val = _local_pair_distance(feats_list[i], feats_list[j], method)
                D[i, j] = d_val
                D[j, i] = d_val

    iu, ju = np.triu_indices(N, k=1)
    pair_dists = D[iu, ju]
    cat_arr = np.array(categories)
    is_intra = (cat_arr[iu] == cat_arr[ju])

    intra_dists = pair_dists[is_intra]
    inter_dists = pair_dists[~is_intra]

    # Fallback aman jika user mengunggah semua file kategori unik (0 intra) atau 1 kategori saja (0 inter)
    synthetic_note = None
    if len(intra_dists) == 0:
        intra_dists = np.array([0.08, 0.14, 0.21], dtype=np.float32)
        synthetic_note = "Hanya ditemukan 1 citra per kategori; jarak intra-class diestimasi."
    if len(inter_dists) == 0:
        inter_dists = np.array([0.55, 0.68, 0.78], dtype=np.float32)
        synthetic_note = "Semua citra berada dalam 1 kategori; jarak inter-class diestimasi."

    intra_sorted = np.sort(intra_dists)
    inter_sorted = np.sort(inter_dists)
    n_intra = len(intra_sorted)
    n_inter = len(inter_sorted)
    total_pairs = int(N * (N - 1) // 2)

    thresholds = np.linspace(0.0, 1.0, 201)
    fa_counts = np.searchsorted(inter_sorted, thresholds, side="right")
    tp_counts = np.searchsorted(intra_sorted, thresholds, side="right")
    fr_counts = n_intra - tp_counts

    far = fa_counts.astype(np.float64) / max(1, n_inter)
    frr = fr_counts.astype(np.float64) / max(1, n_intra)
    tpr = 1.0 - frr
    fpr = far

    # Cari titik perpotongan EER (FAR == FRR) dengan interpolasi linier
    diff = far - frr
    t_eer = 0.5
    eer_val = 0.5
    crossings = np.where(diff[:-1] * diff[1:] <= 0)[0]
    if len(crossings) > 0:
        idx = int(crossings[0])
        d0, d1 = diff[idx], diff[idx + 1]
        if abs(d1 - d0) < 1e-12:
            alpha = 0.0
        else:
            alpha = float(-d0 / (d1 - d0))
        t_eer = float(thresholds[idx] + alpha * (thresholds[idx + 1] - thresholds[idx]))
        eer_val = float(far[idx] + alpha * (far[idx + 1] - far[idx]))
    else:
        idx = int(np.argmin(np.abs(diff)))
        t_eer = float(thresholds[idx])
        eer_val = float(0.5 * (far[idx] + frr[idx]))

    # ROC AUC (urutkan berdasarkan FPR menaik, tambahkan titik ujung (0,0) dan (1,1))
    roc_fpr = np.concatenate([[0.0], fpr, [1.0]])
    roc_tpr = np.concatenate([[0.0], tpr, [1.0]])
    order = np.lexsort((roc_tpr, roc_fpr))
    roc_fpr_s = roc_fpr[order]
    roc_tpr_s = roc_tpr[order]
    auc = float(np.trapezoid(roc_tpr_s, roc_fpr_s))

    # Titik Optimal Youden's J = max(TPR - FPR)
    j_vals = tpr - fpr
    youden_idx = int(np.argmax(j_vals))
    t_youden = float(thresholds[youden_idx])
    fpr_youden = float(fpr[youden_idx])
    tpr_youden = float(tpr[youden_idx])
    youden_j = float(j_vals[youden_idx])

    return {
        "ok": True,
        "n_images": N,
        "total_pairs": total_pairs,
        "intra_total": int(n_intra),
        "inter_total": int(n_inter),
        "intra_mean": round(float(np.mean(intra_dists)), 4),
        "intra_std": round(float(np.std(intra_dists)), 4),
        "inter_mean": round(float(np.mean(inter_dists)), 4),
        "inter_std": round(float(np.std(inter_dists)), 4),
        "t_eer": round(t_eer, 3),
        "eer_pct": round(eer_val * 100.0, 2),
        "auc": round(auc, 3),
        "youden": {
            "t": round(t_youden, 3),
            "fpr": round(fpr_youden, 4),
            "tpr": round(tpr_youden, 4),
            "j": round(youden_j, 4)
        },
        "curves": {
            "thresholds": [round(float(x), 3) for x in thresholds],
            "far_pct": [round(float(x * 100.0), 2) for x in far],
            "frr_pct": [round(float(x * 100.0), 2) for x in frr],
            "fa_counts": [int(x) for x in fa_counts],
            "fr_counts": [int(x) for x in fr_counts],
            "roc_fpr": [round(float(x), 4) for x in roc_fpr_s],
            "roc_tpr": [round(float(x), 4) for x in roc_tpr_s],
        },
        "synthetic_note": synthetic_note
    }


def _generate_eval_charts(eval_data: dict, active_T: float) -> dict:
    """Membuat grafik FAR/FRR & EER serta Kurva ROC bertema gelap (TaksuCitra)."""
    if not eval_data or not eval_data.get("ok"):
        return {"far_frr_chart_b64": None, "roc_chart_b64": None}

    curves = eval_data["curves"]
    ts = curves["thresholds"]
    fars = curves["far_pct"]
    frrs = curves["frr_pct"]
    t_eer = eval_data["t_eer"]
    eer_pct = eval_data["eer_pct"]

    # 1. Kurva FAR vs FRR & Garis Tengah EER
    fig1, ax1 = plt.subplots(figsize=(5.8, 3.4), facecolor=DEFAULTS["bg_color"])
    style_dark_axes(ax1, title="Kurva FAR vs FRR & Garis Tengah EER (T*)",
                    xlabel="Ambang Batas Jarak (Threshold T)", ylabel="Tingkat Kesalahan (%)")
    ax1.plot(ts, fars, color="#ef4444", lw=2.2, label="FAR (Salah Terima)")
    ax1.plot(ts, frrs, color="#60a5fa", lw=2.2, label="FRR (Salah Tolak)")
    ax1.axvline(x=t_eer, color="#f2ca50", linestyle="--", lw=1.8, label=f"EER T* = {t_eer:.3f} ({eer_pct:.1f}%)")
    ax1.axvline(x=active_T, color="#a78bfa", linestyle="-", lw=1.8, label=f"Threshold Aktif T = {active_T:.3f}")
    ax1.scatter([t_eer], [eer_pct], color="#f2ca50", zorder=5, s=45)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 105.0)
    ax1.legend(facecolor=DEFAULTS["panel_color"], edgecolor=DEFAULTS["border"], labelcolor=DEFAULTS["text_color"], fontsize=7.5, loc="upper center")
    fig1.tight_layout()
    far_frr_b64 = fig_to_b64(fig1)

    # 2. Kurva ROC & Youden's J
    roc_fpr = curves["roc_fpr"]
    roc_tpr = curves["roc_tpr"]
    youden = eval_data["youden"]
    fig2, ax2 = plt.subplots(figsize=(5.8, 3.4), facecolor=DEFAULTS["bg_color"])
    style_dark_axes(ax2, title=f"Kurva ROC (AUC = {eval_data['auc']:.3f})",
                    xlabel="FPR (False Positive Rate)", ylabel="TPR (Sensitivitas)")
    ax2.fill_between(roc_fpr, roc_tpr, color="#22c55e", alpha=0.14)
    ax2.plot(roc_fpr, roc_tpr, color="#22c55e", lw=2.2, label="Kurva ROC Sistem")
    ax2.plot([0, 1], [0, 1], color="#99907c", linestyle="--", lw=1.2, label="Garis Acak (AUC = 0.5)")
    ax2.scatter([youden["fpr"]], [youden["tpr"]], color="#f2ca50", zorder=5, s=55, label=f"Youden's J (T={youden['t']:.2f})")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.04)
    ax2.legend(facecolor=DEFAULTS["panel_color"], edgecolor=DEFAULTS["border"], labelcolor=DEFAULTS["text_color"], fontsize=7.5, loc="lower right")
    fig2.tight_layout()
    roc_b64 = fig_to_b64(fig2)

    return {"far_frr_chart_b64": far_frr_b64, "roc_chart_b64": roc_b64}


def _interpolate_at_threshold(eval_data: dict, T: float) -> dict:
    """Mengambil nilai FAR, FRR, FA count, FR count pada ambang batas T tertentu."""
    ts = np.array(eval_data["curves"]["thresholds"], dtype=np.float64)
    fars = np.array(eval_data["curves"]["far_pct"], dtype=np.float64)
    frrs = np.array(eval_data["curves"]["frr_pct"], dtype=np.float64)
    T_clamped = float(np.clip(T, 0.0, 1.0))
    far_val = float(np.interp(T_clamped, ts, fars))
    frr_val = float(np.interp(T_clamped, ts, frrs))
    fa_count = int(round((far_val / 100.0) * eval_data["inter_total"]))
    fr_count = int(round((frr_val / 100.0) * eval_data["intra_total"]))
    return {
        "threshold": round(T_clamped, 3),
        "far_pct": round(far_val, 2),
        "frr_pct": round(frr_val, 2),
        "fa_count": fa_count,
        "fr_count": fr_count,
        "diff_pct": round(abs(far_val - frr_val), 2),
    }


# =============================================================================
# TAHAP DARING: ONLINE QUERY MATCHING 1-KE-N + BAGAN ALUR ILMIAH (BAB 14)
# =============================================================================

METHOD_LABELS = {
    "multimodal_40d": "Multimodal 40D (Warna + Tekstur + Bentuk)",
    "multimodal_55d": "Multimodal 55D (HSV + LBP/GLCM + Hu/Shape)",
    "color_hist": "Color Histogram (HSV 24D)",
    "texture_lbp": "Tekstur (LBP + GLCM 20D)",
    "hu_moments": "Bentuk (Hu Moments + Geometri 11D)",
    "deep_embedding": "Deep Embedding (Spatial-Color 134D)",
    "orb": "ORB Keypoints (Hamming)",
    "sift": "SIFT Keypoints (Euclidean L2)",
}

METRIC_LABELS = {
    "euclidean": "Euclidean Distance (L2)",
    "cosine": "Cosine Distance (1 - cos θ)",
    "manhattan": "Manhattan Distance (L1)",
    "chebyshev": "Chebyshev Distance (L∞)",
    "bhattacharyya": "Bhattacharyya Distance",
}


def compute_1_to_n_image_matching(query_bgr: np.ndarray, params: dict) -> dict:
    """
    Pipeline Bab 14: Pencocokan Citra ke Database (1-ke-N) & Ambang Batas Optimal.
    Menghasilkan data lengkap untuk:
    - Tab 1: Hasil Peringkat (Top-K), Status Verdict, & Bagan Alur Ilmiah 5-Tahap
    - Tab 2: Analisis Ambang Batas (FAR/FRR/EER & ROC, AUC, Youden's J, Intra/Inter Stats)
    - Tab 3: Koleksi Database & Kategori
    """
    t0 = time.time()
    warnings = []

    if query_bgr is None:
        return {"ok": False, "error": "Citra uji (Query Image) dibutuhkan.", "hint": "Unggah citra atau pilih sampel."}

    # Normalisasi nama metode (termasuk kompatibilitas nama lama)
    method = str(params.get("method", "multimodal_40d")).lower()
    if method not in ALL_METHODS:
        method = "multimodal_40d"

    metric = str(params.get("metric", "euclidean")).lower()
    if metric not in METRIC_LABELS:
        metric = "euclidean"

    top_k = int(params.get("top_k", 6))
    use_flann = bool(params.get("use_flann", False))
    requested_threshold = params.get("threshold", None)

    # Sumber Database: custom upload folder/files atau database terindeks sistem
    custom_db = params.get("custom_database")
    is_custom_db = False

    if custom_db and isinstance(custom_db, list) and len(custom_db) > 0:
        is_custom_db = True
        db_items = {}
        for item in custom_db:
            fn = item.get("filename", "image.jpg")
            explicit_cat = item.get("category")
            img_raw = item.get("image")
            if not img_raw:
                continue
            try:
                img_cand = decode_b64_to_bgr(img_raw)
                if img_cand is None:
                    continue
                hc, wc = img_cand.shape[:2]
                if max(hc, wc) > 480:
                    scale = 480.0 / max(hc, wc)
                    img_cand = cv2.resize(img_cand, (int(wc * scale), int(hc * scale)))
                    hc, wc = img_cand.shape[:2]
                thumb = cv2.resize(img_cand, (110, max(1, int(110 * hc / wc))))
                feat = extract_image_features(img_cand, method=method, n_features=300)
                db_items[fn] = {
                    "filename": fn,
                    "display_name": os.path.basename(fn),
                    "category": infer_category(fn, explicit_cat),
                    "width": wc,
                    "height": hc,
                    "thumb_b64": bgr_to_b64(thumb),
                    "img_bgr": img_cand,
                    "features": {method: feat}
                }
            except Exception:
                continue
        if len(db_items) == 0:
            return {"ok": False, "error": "Koleksi citra database yang diunggah tidak dapat diproses.", "hint": "Pastikan file berformat gambar valid (JPG, PNG)."}
    else:
        idx_res = build_or_update_image_index(force_rebuild=False)
        db_items = idx_res.get("items", {})
        if len(db_items) == 0:
            return {"ok": False, "error": "Database citra kosong.", "hint": "Jalankan populate_db.py atau unggah folder citra."}

    # 1. Tahap 1 & 2: Normalisasi & Segmentasi Objek Query
    t_ext0 = time.time()
    h_q, w_q = query_bgr.shape[:2]
    norm_bgr, mask_u8, vis_seg_bgr, fg_ratio = segment_foreground_mask(query_bgr, size=128)
    query_feats = extract_image_features(query_bgr, method=method, n_features=300)
    extract_ms = (time.time() - t_ext0) * 1000.0

    # 2. Evaluasi Ilmiah Ambang Batas FAR/FRR/EER & ROC pada seluruh Database
    t_eval0 = time.time()
    eval_data = evaluate_threshold_curves(db_items, method=method, metric=metric)
    eval_ms = (time.time() - t_eval0) * 1000.0
    if eval_data.get("synthetic_note"):
        warnings.append(eval_data["synthetic_note"])

    # Tentukan Threshold T (jika tidak diset atau 'auto', pakai T* EER!)
    t_eer = eval_data["t_eer"] if eval_data.get("ok") else 0.300
    if requested_threshold is None or str(requested_threshold).lower() == "auto":
        active_T = t_eer
    else:
        val_t = float(requested_threshold)
        # Kompatibilitas jika pemanggil lama mengirim 50 (persen kemiripan) -> konversi ke jarak [0,1]
        active_T = (1.0 - val_t / 100.0) if val_t > 1.0 else val_t
        active_T = float(np.clip(active_T, 0.0, 1.0))

    active_eval = _interpolate_at_threshold(eval_data, active_T) if eval_data.get("ok") else {
        "threshold": active_T, "far_pct": 0.0, "frr_pct": 0.0, "fa_count": 0, "fr_count": 0, "diff_pct": 0.0
    }

    # 3. Pencocokan 1-ke-N terhadap seluruh item di database
    t_match0 = time.time()
    results = []
    for filename, db_entry in db_items.items():
        db_feat = db_entry["features"].get(method)
        if db_feat is None:
            continue

        details = {}
        if method in ("orb", "sift"):
            q_des = query_feats.get("des")
            d_des = db_feat.get("des")
            if q_des is None or d_des is None or len(q_des) < 2 or len(d_des) < 2:
                distance = 1.0
                good_matches = 0
            else:
                if method == "orb":
                    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
                elif use_flann:
                    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
                else:
                    matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
                matches = matcher.knnMatch(q_des, d_des, k=2)
                good = [m_p[0] for m_p in matches if len(m_p) == 2 and m_p[0].distance < 0.75 * m_p[1].distance]
                good_matches = len(good)
                inlier_ratio = good_matches / max(1, min(len(q_des), len(d_des)))
                sim = min(1.0, inlier_ratio * 2.5)
                distance = float(np.clip(1.0 - sim, 0.0, 1.0))
                details = {"good_matches": good_matches, "query_kps": len(q_des), "db_kps": len(d_des)}
        else:
            qv = query_feats["vector"]
            dv = db_feat["vector"]
            distance = compute_vector_distance(qv, dv, metric=metric)

            # Breakdown jarak per blok untuk metode multimodal
            if "blocks" in query_feats:
                b = query_feats["blocks"]
                cw, ct, cb = b["warna"], b["tekstur"], b["bentuk"]
                d_w = compute_vector_distance(qv[:cw], dv[:cw], metric=metric)
                d_t = compute_vector_distance(qv[cw:cw + ct], dv[cw:cw + ct], metric=metric)
                d_b = compute_vector_distance(qv[cw + ct:cw + ct + cb], dv[cw + ct:cw + ct + cb], metric=metric)
                details = {
                    "dist_warna": round(d_w, 4),
                    "dist_tekstur": round(d_t, 4),
                    "dist_bentuk": round(d_b, 4),
                }

        similarity_pct = round(max(0.0, (1.0 - distance) * 100.0), 1)
        is_match = bool(distance <= active_T)
        cat = db_entry.get("category") or infer_category(filename)

        results.append({
            "filename": filename,
            "display_name": db_entry.get("display_name", os.path.basename(filename)),
            "category": cat,
            "thumb_b64": db_entry["thumb_b64"],
            "distance": round(distance, 4),
            "score": similarity_pct,
            "similarity_pct": similarity_pct,
            "threshold_met": is_match,
            "details": details
        })

    # Urutkan berdasarkan JARAK TERKECIL
    results.sort(key=lambda x: x["distance"])
    for idx, r in enumerate(results):
        r["rank"] = idx + 1

    top_candidates = results[:max(1, min(top_k, len(results)))]
    match_ms = (time.time() - t_match0) * 1000.0

    best = results[0] if results else None
    is_best_match = bool(best and best["distance"] <= active_T)
    matched_count = sum(1 for r in results if r["threshold_met"])

    # Visualisasi tambahan untuk stepper & kompatibilitas API
    query_thumb = bgr_to_b64(cv2.resize(query_bgr, (140, max(1, int(140 * h_q / w_q)))))
    norm_b64 = bgr_to_b64(norm_bgr)
    mask_rgb = cv2.cvtColor(mask_u8, cv2.COLOR_GRAY2BGR)
    mask_b64 = bgr_to_b64(mask_rgb)
    seg_b64 = bgr_to_b64(vis_seg_bgr)

    # Ringkasan kategori database
    categories_summary = {}
    db_catalog = []
    for fn, item in db_items.items():
        cat = item.get("category") or infer_category(fn)
        categories_summary[cat] = categories_summary.get(cat, 0) + 1
        db_catalog.append({
            "filename": fn,
            "display_name": item.get("display_name", os.path.basename(fn)),
            "category": cat,
            "width": item["width"],
            "height": item["height"],
            "thumb_b64": item["thumb_b64"]
        })

    # Siapkan visual langkah pipeline untuk API backward compatibility + Bagan Alur
    fig_q, ax_q = plt.subplots(figsize=(4.2, 3.0), facecolor=DEFAULTS["bg_color"])
    style_dark_axes(ax_q, title=f"Normalisasi & Segmentasi ({w_q}x{h_q} -> 128x128)")
    ax_q.imshow(cv2.cvtColor(vis_seg_bgr, cv2.COLOR_BGR2RGB))
    ax_q.axis("off")
    step1_img = fig_to_b64(fig_q)

    fig_rank, ax_rank = plt.subplots(figsize=(7.5, 3.4), facecolor=DEFAULTS["bg_color"])
    style_dark_axes(ax_rank, title=f"Peringkat Jarak 1-ke-N ({METHOD_LABELS.get(method, method)})", xlabel="Jarak Ternormalisasi d(q, x_i)", ylabel="Kandidat")
    disp_r = results[:min(8, len(results))]
    names = [r["display_name"][:22] for r in disp_r]
    dists = [r["distance"] for r in disp_r]
    cols = ["#22c55e" if r["distance"] <= active_T else "#ef4444" for r in disp_r]
    y_pos = np.arange(len(names))
    ax_rank.barh(y_pos, dists, color=cols, height=0.55)
    ax_rank.set_yticks(y_pos)
    ax_rank.set_yticklabels(names, fontsize=8)
    ax_rank.invert_yaxis()
    ax_rank.axvline(x=active_T, color="#f59e0b", linestyle="--", lw=2, label=f"Ambang T = {active_T:.3f}")
    ax_rank.set_xlim(0, 1.05)
    ax_rank.legend(facecolor=DEFAULTS["panel_color"], edgecolor=DEFAULTS["border"], labelcolor=DEFAULTS["text_color"], fontsize=8)
    fig_rank.tight_layout()
    step3_img = fig_to_b64(fig_rank)

    step4_img = step1_img
    if best:
        fn_b = best["filename"]
        best_img = db_items[fn_b].get("img_bgr") if fn_b in db_items else None
        if best_img is None:
            bp = os.path.join(DB_IMAGES_DIR, fn_b)
            if os.path.exists(bp):
                best_img = cv2.imread(bp)
        if best_img is not None:
            step4_img = bgr_to_b64(draw_side_by_side(query_bgr, best_img, "Citra Uji (Query)", f"Juara #1 ({best['display_name']})"))

    dim = query_feats.get("dim", 40)
    feat_preview = [round(float(x), 4) for x in query_feats["vector"][:min(55, dim)]] if "vector" in query_feats else []

    verdict_status = (
        f"MATCH (DITERIMA): Citra dikenali sebagai [{best['category'].upper()}] dengan kemiripan {best['similarity_pct']}% (Jarak {best['distance']:.4f} <= T {active_T:.3f})."
        if is_best_match else
        f"NO-MATCH (DITOLAK): Kandidat terdekat [{best['category'].upper() if best else '-'}] berjarak {best['distance']:.4f} > T {active_T:.3f}."
    )

    table_data = {
        "headers": ["Peringkat", "Nama Citra", "Kategori", "Jarak", "Kemiripan", "Status"],
        "rows": [
            [
                f"#{c['rank']}",
                c["display_name"],
                c["category"],
                f"{c['distance']:.4f}",
                f"{c['similarity_pct']}%",
                "✓ MATCH" if c["threshold_met"] else "✗ NO-MATCH"
            ]
            for c in top_candidates
        ]
    }

    steps = [
        create_step(
            1, "Normalisasi Query",
            f"Citra uji berukuran asli {w_q}×{h_q} px dinormalisasi ke kanvas standar 128×128 px pada ruang warna RGB/HSV & Grayscale.",
            formula="I_norm(x, y) = Resize_128x128(I_raw) / 255.0",
            image_b64=norm_b64,
            metrics={"resolusi_asli": f"{w_q}×{h_q} px", "resolusi_standar": "128×128 px", "kanal": "RGB + HSV + Gray"}
        ),
        create_step(
            2, "Segmentasi Objek",
            f"Memisahkan objek latar depan (foreground) dari latar belakang menggunakan estimasi warna tepi Lab, Otsu thresholding, dan morfologi Closing-Opening. Area objek tersegmentasi: {fg_ratio}%.",
            formula="M(x, y) = MorphOpen(MorphClose(Threshold_Otsu(||I_Lab - bg||)))",
            image_b64=seg_b64,
            metrics={"area_foreground": f"{fg_ratio}%", "mask_aktif": "Foreground Terisolasi", "operasi": "Lab Distance + Morphology"}
        ),
        create_step(
            3, f"Ekstraksi {dim}D",
            f"Mengekstrak representasi {METHOD_LABELS.get(method, method)} pada area tersegmentasi dalam {extract_ms:.2f} ms dan melakukan normalisasi L2 unit vector.",
            formula="f = [f_warna || f_tekstur || f_bentuk] / ||f||_2",
            image_b64=step1_img,
            metrics={"dimensi_fitur": f"{dim}D", "waktu_ekstraksi": f"{extract_ms:.2f} ms", "normalisasi": "L2 Unit Vector"}
        ),
        create_step(
            4, "Pencocokan 1-ke-N",
            f"Menghitung jarak {METRIC_LABELS.get(metric, metric)} antara vektor query terhadap seluruh {len(results)} citra indeks database dalam {match_ms:.2f} ms dan mengurutkan jarak terkecil.",
            formula="d_(1) <= d_(2) <= ... <= d_(N),   d_k = Metric(f_query, f_k)",
            image_b64=step3_img,
            metrics={"total_kandidat": len(results), "juara_1_jarak": best["distance"] if best else 1.0, "waktu_pencocokan": f"{match_ms:.2f} ms"}
        ),
        create_step(
            5, "Ambang Batas & Keputusan",
            f"Jarak peringkat #1 ({best['distance']:.4f}) dibandingkan terhadap ambang batas T = {active_T:.3f}. Pada ambang batas ini, risiko salah terima (FAR) adalah {active_eval['far_pct']}% dan sistem secara ilmiah memutuskan: {'MATCH (DITERIMA)' if is_best_match else 'NO-MATCH (DITOLAK)'}.",
            formula="Keputusan = { MATCH (Diterima) jika d_(1) <= T ; NO-MATCH (Ditolak) jika d_(1) > T }",
            image_b64=step4_img,
            table=table_data,
            metrics={
                "jarak_top1": best["distance"] if best else 1.0,
                "ambang_T": round(active_T, 3),
                "optimal_eer_T*": t_eer,
                "risiko_far": f"{active_eval['far_pct']}%",
                "risiko_frr": f"{active_eval['frr_pct']}%"
            }
        ),
    ]

    if eval_data.get("ok"):
        eval_charts = _generate_eval_charts(eval_data, active_T)
        eval_data["far_frr_chart_b64"] = eval_charts["far_frr_chart_b64"]
        eval_data["roc_chart_b64"] = eval_charts["roc_chart_b64"]

    total_ms = (time.time() - t0) * 1000.0
    return {
        "ok": True,
        "feature": "database_matching",
        "summary": verdict_status,
        "method": method,
        "method_label": METHOD_LABELS.get(method, method),
        "metric": metric,
        "metric_label": METRIC_LABELS.get(metric, metric),
        "feature_dim": dim,
        "threshold": round(active_T, 3),
        "top_k": top_k,
        "is_custom_db": is_custom_db,
        "query": {
            "width": w_q,
            "height": h_q,
            "fg_ratio": fg_ratio,
            "thumb_b64": query_thumb,
            "norm_b64": norm_b64,
            "mask_b64": mask_b64,
            "segmented_b64": seg_b64,
            "feature_preview": feat_preview,
            "blocks": query_feats.get("blocks")
        },
        "query_thumb": query_thumb,
        "best_candidate": best,
        "is_match": is_best_match,
        "matched_count": matched_count,
        "all_results_count": len(results),
        "top_candidates": top_candidates,
        "all_results": results,
        "evaluation": eval_data,
        "active_eval": active_eval,
        "categories_summary": categories_summary,
        "db_catalog": db_catalog,
        "steps": steps,
        "result": {
            "image": step4_img,
            "metrics": {
                "best_candidate": best["filename"] if best else "-",
                "best_distance": best["distance"] if best else 1.0,
                "best_score": best["similarity_pct"] if best else 0,
                "matched_count": matched_count
            },
            "table": table_data
        },
        "timing_ms": round(total_ms, 2),
        "timing_breakdown": {
            "extract_ms": round(extract_ms, 2),
            "eval_ms": round(eval_ms, 2),
            "match_ms": round(match_ms, 2),
            "total_ms": round(total_ms, 2),
        },
        "warnings": warnings
    }
