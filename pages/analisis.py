import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from datetime import datetime
from utils.fossil_engine import (
    analyze_morphology,
    apply_clahe_rgb,
    build_report_markdown,
    detect_and_crop_fossil,
    load_ai_models,
    load_fossil_data,
    prepare_cnn_input,
)

fossil_data = load_fossil_data()
class_names: list[str] = fossil_data["class_names"]
kelompok_mapping: dict[str, str] = fossil_data["kelompok_mapping"]
paleontology_db: dict[str, dict[str, str]] = fossil_data["paleontology_db"]

yolo_detector, cnn_classifier = load_ai_models()

uploaded_file = st.file_uploader(
    "Unggah foto spesimen fosil",
    type=["jpg", "jpeg", "png"],
    key="fossil_uploader",
)

if uploaded_file is not None:
    file_sig = (uploaded_file.name, uploaded_file.size)
    if st.session_state.get("scan_file_sig") != file_sig:
        orig_rgb = np.array(Image.open(uploaded_file).convert("RGB"))

        with st.spinner("Memproses foto spesimen fosil..."):
            annotated_rgb, crop_rgb, det_conf, is_yolo = detect_and_crop_fossil(
                orig_rgb, yolo_detector
            )
            enhanced_crop_rgb = apply_clahe_rgb(crop_rgb)
            cnn_input_rgb = prepare_cnn_input(crop_rgb)
            probs = cnn_classifier.predict(
                np.expand_dims(cnn_input_rgb.astype(np.float32), axis=0),
                verbose=0,
            )[0]
            morph_metrics, contour_vis, edge_map = analyze_morphology(enhanced_crop_rgb)

            st.session_state["scan_file_sig"] = file_sig
            st.session_state["scan_result"] = {
                "filename": uploaded_file.name,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "orig_rgb": orig_rgb,
                "annotated_rgb": annotated_rgb,
                "enhanced_crop_rgb": enhanced_crop_rgb,
                "cnn_input_rgb": cnn_input_rgb,
                "det_conf": det_conf,
                "is_yolo": is_yolo,
                "probs": probs,
                "morph_metrics": morph_metrics,
                "contour_vis": contour_vis,
                "edge_map": edge_map,
            }

if "scan_result" not in st.session_state:
    st.info(
        "Unggah foto spesimen fosil di atas untuk memulai pemindaian dan analisis.",
        title="Siap memindai spesimen",
        icon=":material/upload_file:",
    )
    st.stop()

res = st.session_state["scan_result"]
probs = res["probs"]
top_indices = np.argsort(probs)[::-1]
best_idx = int(top_indices[0])
best_class = class_names[best_idx]
best_conf = float(probs[best_idx]) * 100
best_group = kelompok_mapping[best_class]
paleo_info = paleontology_db[best_class]
morph_metrics = res["morph_metrics"]

img_c1, img_c2, img_c3 = st.columns(3)
with img_c1:
    st.image(
        res["orig_rgb"],
        caption=f"Citra asli ({res['orig_rgb'].shape[1]}×{res['orig_rgb'].shape[0]} px)",
        alt="Foto asli spesimen fosil yang diunggah",
        width="stretch",
    )
with img_c2:
    det_caption = (
        f"Deteksi YOLO ({res['det_conf']:.2f}%)"
        if res["is_yolo"]
        else "Deteksi YOLO (0.00% — citra penuh)"
    )
    st.image(
        res["annotated_rgb"],
        caption=det_caption,
        alt="Hasil deteksi objek spesimen fosil",
        width="stretch",
    )
with img_c3:
    crop_w, crop_h = res["cnn_input_rgb"].shape[1], res["cnn_input_rgb"].shape[0]
    st.image(
        res["cnn_input_rgb"],
        caption=f"Crop & CLAHE ({crop_w}×{crop_h} px)",
        alt="Potongan spesimen fosil setelah resize dan normalisasi pencahayaan CLAHE",
        width="stretch",
    )

m1, m2, m3, m4 = st.columns(4)
m1.metric(
    "Kelompok utama",
    best_group,
    border=True,
    height="stretch"
)
m2.metric(
    "Prediksi takson",
    best_class,
    border=True,
    height="stretch"
)
m3.metric(
    "Deteksi objek",
    f"{res['det_conf']:.1f}%" if res["is_yolo"] else "0.0%",
    border=True,
    height="stretch",
)
m4.metric(
    "Kategori bentuk",
    morph_metrics["Kategori Bentuk"].split(" / ")[0],
    border=True,
    height="stretch",
)

tab_id, tab_morph, tab_paleo, tab_report = st.tabs(
    ["Identifikasi", "Morfologi", "Paleontologi", "Laporan"],
    on_change="rerun",
    key="analysis_tabs",
)

if tab_id.open:
    with tab_id:
        st.write(f"**Kandidat genus / spesies:** *{paleo_info['genus_kandidat']}*")
        st.write(f"**Hierarki taksonomi:** Filum *{paleo_info['filum']}* → Kelas *{paleo_info['kelas']}* → Ordo *{paleo_info['ordo']}*")

        all_preds_df = pd.DataFrame(
            [
                {
                    "Peringkat": rank + 1,
                    "Takson / Kelas": class_names[int(idx)],
                    "Kelompok Utama": kelompok_mapping[class_names[int(idx)]],
                    "Kandidat Genus/Spesies": paleontology_db[class_names[int(idx)]]["genus_kandidat"],
                    "Skor Keyakinan (%)": round(float(probs[int(idx)]) * 100, 2),
                }
                for rank, idx in enumerate(top_indices)
            ]
        )

        st.dataframe(
            all_preds_df,
            height="content",
            alt="Tabel seluruh kandidat takson fosil beserta skor keyakinan model",
            hide_index=True,
            column_config={
                "Skor Keyakinan (%)": st.column_config.ProgressColumn(
                    "Skor Keyakinan (%)",
                    min_value=0,
                    max_value=100,
                    format="%.2f%%",
                ),
            },
        )

if tab_morph.open:
    with tab_morph:
        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            st.image(
                res["enhanced_crop_rgb"],
                caption="Citra spesimen (CLAHE)",
                alt="Citra spesimen setelah prapemrosesan CLAHE",
                width="stretch",
            )
        with mc2:
            st.image(
                res["contour_vis"],
                caption="Segmentasi kontur & bounding box",
                alt="Visualisasi kontur utama dan kotak pembatas spesimen fosil",
                width="stretch",
            )
        with mc3:
            st.image(
                res["edge_map"],
                caption="Peta ornamentasi & tepi (Canny)",
                alt="Peta tepi Canny yang menampilkan kepadatan ornamentasi permukaan fosil",
                width="stretch",
            )

        df_morph = pd.DataFrame(
            [(k, str(v)) for k, v in morph_metrics.items()],
            columns=["Parameter morfologi", "Hasil analisis"],
        )
        st.table(
            df_morph,
            alt="Tabel parameter morfometri terukur dari analisis OpenCV",
        )

if tab_paleo.open:
    with tab_paleo:
        selected_taxon = st.selectbox(
            "Takson referensi",
            class_names,
            index=best_idx,
            key="analisis_paleo_taxon",
        )
        info = paleontology_db[selected_taxon]

        pc1, pc2 = st.columns(2)
        with pc1:
            with st.container(border=True, height="stretch"):
                st.markdown("**Klasifikasi taksonomi**")
                st.write(f"- **Kelompok utama:** {info['kelompok']}")
                st.write(f"- **Filum:** {info['filum']}")
                st.write(f"- **Kelas:** {info['kelas']}")
                st.write(f"- **Ordo:** {info['ordo']}")
                st.write(f"- **Famili:** {info['famili']}")
                st.write(f"- **Kandidat genus/spesies:** *{info['genus_kandidat']}*")
        with pc2:
            with st.container(border=True, height="stretch"):
                st.markdown("**Konteks geologi & paleoekologi**")
                st.write(f"- **Kisaran umur geologi:** {info['umur_geologi']}")
                st.write(f"- **Lingkungan hidup:** {info['lingkungan_hidup']}")
                st.write(f"- **Distribusi geografis:** {info['distribusi']}")

        st.info(
            info["morfologi_khas"],
            title="Karakteristik morfologi kunci",
            icon=":material/description:",
        )

if tab_report.open:
    with tab_report:
        report_md = build_report_markdown(
            res, best_class, best_conf, best_group, paleo_info, morph_metrics
        )

        st.download_button(
            label="Unduh laporan (.md)",
            data=report_md,
            file_name=f"Laporan_GeoFossil_{best_class.replace(' ', '_')}.md",
            mime="text/markdown",
            icon=":material/download:",
            type="primary",
            key="dl_report_md",
        )

        with st.container(border=True):
            st.markdown(report_md)
