import streamlit as st

with st.container(border=True):
    st.subheader("GeoFossil AI", text_alignment="center")
    st.markdown(
        "Kecerdasan buatan untuk mengidentifikasi spesimen fosil yang memadukan **YOLOv8** dan **CNN MobileNetV2** untuk pembelajaran paleontologi bagi mahasiswa maupun peneliti.",
        text_alignment="center",
    )
    with st.container(horizontal=True, horizontal_alignment="center"):
        if st.button(
            "Mulai analisis fosil",
            type="primary",
            key="home_go_scan",
        ):
            st.switch_page("pages/analisis.py")

st.subheader("Panduan penggunaan", text_alignment="center")
c1, c2, c3 = st.columns(3)
with c1:
    with st.container(border=True, height="stretch"):
        st.markdown("**1. Pindai spesimen**")
        st.write(
            "Kirimkan foto spesimen di halaman **Analisis Fosil** agar objek fosil terdeteksi otomatis oleh YOLO dan diperjelas kontrasnya lewat CLAHE."
        )
with c2:
    with st.container(border=True, height="stretch"):
        st.markdown("**2. Identifikasi & morfologi**")
        st.write(
            "Lihat prediksi takson dan tingkat keyakinan CNN MobileNetV2, lengkap dengan proporsi bentuk, simetri, serta kerapatan ornamentasi tepi Canny."
        )
with c3:
    with st.container(border=True, height="stretch"):
        st.markdown("**3. Info & laporan**")
        st.write(
            "Telusuri umur geologi, sebaran wilayah, dan lingkungan purba fosil, lalu simpan ringkasannya sebagai laporan markdown"
        )
