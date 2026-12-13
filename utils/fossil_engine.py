import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from ultralytics import YOLO

IMG_SIZE = (224, 224)
ROOT_DIR = Path(__file__).resolve().parent.parent
YOLO_WEIGHTS_PATH = ROOT_DIR / "models" / "yolo_detector.pt"
CNN_MODEL_PATH = ROOT_DIR / "models" / "cnn_classifier.keras"
DATA_JSON_PATH = ROOT_DIR / "data" / "fossil_data.json"


@st.cache_data
def load_fossil_data() -> dict[str, Any]:
    """Memuat daftar kelas, pemetaan kelompok, dan informasi paleontologi dari JSON."""
    with DATA_JSON_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def apply_clahe_rgb(img_rgb: np.ndarray) -> np.ndarray:
    """Menormalisasi pencahayaan CLAHE (LAB, clipLimit=1.5, tileGridSize=8x8) sesuai tahap 3.1."""
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l_norm = clahe.apply(l_chan)
    merged = cv2.cvtColor(cv2.merge((l_norm, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    return cv2.cvtColor(merged, cv2.COLOR_BGR2RGB)


def prepare_cnn_input(crop_rgb: np.ndarray) -> np.ndarray:
    """Resize ke IMG_SIZE (INTER_AREA) lalu normalisasi CLAHE identik dengan prapemrosesan training."""
    resized = cv2.resize(crop_rgb, IMG_SIZE, interpolation=cv2.INTER_AREA)
    return apply_clahe_rgb(resized)


@st.cache_resource(max_entries=1)
def load_ai_models():
    """Memuat model deteksi YOLO dan klasifikasi CNN (MobileNetV2)."""
    yolo_det = YOLO(str(YOLO_WEIGHTS_PATH))
    cnn_clf = tf.keras.models.load_model(str(CNN_MODEL_PATH))
    return yolo_det, cnn_clf


def detect_and_crop_fossil(img_rgb: np.ndarray, yolo_det):
    """Mendeteksi spesimen dengan YOLO (imgsz=224) dan mengembalikan citra beranotasi serta crop."""
    h, w, _ = img_rgb.shape
    res = yolo_det(img_rgb, imgsz=IMG_SIZE[0], verbose=False)[0]
    annotated = cv2.cvtColor(res.plot(), cv2.COLOR_BGR2RGB)

    if len(res.boxes) > 0:
        best_idx = int(res.boxes.conf.argmax())
        box = res.boxes[best_idx]
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        conf = float(box.conf[0]) * 100
        crop = img_rgb[y1:max(y1 + 1, y2), x1:max(x1 + 1, x2)]
        return annotated, crop, conf, True

    return img_rgb.copy(), img_rgb.copy(), 0.0, False


def analyze_morphology(crop_rgb: np.ndarray):
    """Menganalisis morfologi & karakteristik visual citra berbasis OpenCV."""
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if np.mean(thresh == 255) > 0.75:
        thresh = cv2.bitwise_not(thresh)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape
    total_area = float(h * w)

    contour_vis = crop_rgb.copy()
    if contours:
        main_cnt = max(contours, key=cv2.contourArea)
        cv2.drawContours(contour_vis, [main_cnt], -1, (16, 185, 129), 2)
        area = cv2.contourArea(main_cnt)
        perimeter = cv2.arcLength(main_cnt, True)
        bx, by, bw, bh = cv2.boundingRect(main_cnt)
        cv2.rectangle(contour_vis, (bx, by), (bx + bw, by + bh), (37, 99, 235), 2)
        aspect_ratio = round(bw / max(bh, 1), 3)
        circularity = round((4 * np.pi * area) / max(perimeter ** 2, 1e-5), 3)
        area_ratio = round((area / total_area) * 100, 2)
    else:
        aspect_ratio = round(w / max(h, 1), 3)
        circularity = 0.0
        area_ratio = 0.0

    flip_h = cv2.flip(gray, 1)
    flip_v = cv2.flip(gray, 0)
    sym_h = round((1.0 - np.mean(np.abs(gray.astype(float) - flip_h.astype(float))) / 255.0) * 100, 2)
    sym_v = round((1.0 - np.mean(np.abs(gray.astype(float) - flip_v.astype(float))) / 255.0) * 100, 2)

    edges = cv2.Canny(gray, 50, 150)
    ornament_density = round(float(np.mean(edges > 0) * 100), 2)
    mean_brightness = round(float(np.mean(gray)), 2)
    mean_contrast = round(float(np.std(gray)), 2)

    if circularity >= 0.72:
        shape_desc = "Membulat / Spiral-Radial (Melengkung Tertutup)"
    elif aspect_ratio >= 1.65 or aspect_ratio <= 0.60:
        shape_desc = "Memanjang / Silindris-Elongasi"
    else:
        shape_desc = "Oval / Sub-poligonal Kompak"

    if ornament_density >= 14.0:
        surface_desc = "Berornamen Kuat (Rusuk / Sutura / Segmen Rapat)"
    elif ornament_density >= 7.0:
        surface_desc = "Bertekstur Sedang (Goresan / Pori Teramati)"
    else:
        surface_desc = "Permukaan Relatif Halus / Masif"

    metrics: dict[str, Any] = {
        "Dimensi Crop (px)": f"{w} x {h}",
        "Proporsi Area Spesimen (%)": area_ratio,
        "Rasio Aspek (L/T)": aspect_ratio,
        "Indeks Kebulatan (0-1)": circularity,
        "Simetri Bilateral Horizontal (%)": sym_h,
        "Simetri Bilateral Vertikal (%)": sym_v,
        "Rata-rata Kecerahan": mean_brightness,
        "Rata-rata Kontras": mean_contrast,
        "Kepadatan Tepi Canny (%)": ornament_density,
        "Kategori Bentuk": shape_desc,
        "Karakteristik Permukaan": surface_desc,
    }
    return metrics, contour_vis, edges


def build_report_markdown(
    scan_result: dict,
    best_class: str,
    best_conf: float,
    best_group: str,
    paleo_info: dict,
    morph_metrics: dict,
) -> str:
    """Menyusun teks laporan lengkap berformat Markdown."""
    morph_lines = "\n".join([f"- **{k}:** {v}" for k, v in morph_metrics.items()])
    det_mode = f"YOLO ({scan_result['det_conf']:.2f}%)" if scan_result["is_yolo"] else "Citra Penuh (Tanpa BBox)"
    return f"""# LAPORAN IDENTIFIKASI & ANALISIS SPESIMEN FOSIL

- **Nama File Citra:** {scan_result['filename']}
- **Waktu Analisis:** {scan_result['timestamp']}
- **Mode Deteksi Objek:** {det_mode}

## 1. Hasil Identifikasi Taksonomi
- **Kelompok Utama Fosil:** {best_group}
- **Prediksi Kelas / Takson:** {best_class}
- **Skor Keyakinan Model:** {best_conf:.2f}%
- **Kandidat Genus / Spesies:** {paleo_info['genus_kandidat']}
- **Filum / Kelas / Ordo / Famili:** {paleo_info['filum']} / {paleo_info['kelas']} / {paleo_info['ordo']} / {paleo_info['famili']}

## 2. Hasil Analisis Morfologi & Visual (OpenCV)
{morph_lines}

## 3. Informasi Paleontologi & Geologi
- **Kisaran Umur Geologi:** {paleo_info['umur_geologi']}
- **Lingkungan Hidup:** {paleo_info['lingkungan_hidup']}
- **Distribusi Geografis:** {paleo_info['distribusi']}
- **Karakteristik Morfologi Kunci:** {paleo_info['morfologi_khas']}
"""
