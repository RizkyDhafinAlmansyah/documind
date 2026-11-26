import streamlit as st

from rag_jawab import siapkan, cari, buat_prompt
from day1_generate import generate

MODEL = "gemini-3.5-flash-lite"

CONTOH = [
    "Metode mana yang MRR-nya tertinggi?",
    "Apa yang dimaksud dengan ranking ambiguity?",
    "Apakah GastroBot dirancang khusus untuk penyakit jantung?",
    "Berapa biaya berlangganan API Gemini per bulan untuk chatbot Orion Assistant?",
]

st.set_page_config(page_title="DocuMind")

@st.cache_resource
def muat_data():
    return siapkan()          # baca dokumen, potong jadi chunk, muat vektor

chunks, vec = muat_data()

st.title("DocuMind")
st.caption("Tanya jawab dari satu paper tentang evaluasi retrieval pada chatbot RAG. "
           "Jawaban hanya boleh berasal dari potongan paper yang ditemukan.")

if "pertanyaan" not in st.session_state:
    st.session_state["pertanyaan"] = ""

st.write("Contoh pertanyaan (klik, lalu tekan Tanya):")
kolom = st.columns(2)
for n, c in enumerate(CONTOH):
    if kolom[n % 2].button(c, key=f"contoh{n}"):
        st.session_state["pertanyaan"] = c

pertanyaan = st.text_input("Pertanyaanmu", key="pertanyaan")
k = st.slider("K = jumlah chunk yang dikirim ke Gemini", 1, 5, 3)

if st.button("Tanya", type="primary"):
    if not pertanyaan.strip():
        st.warning("Tulis pertanyaan dulu.")
    else:
        jawaban, galat = None, None
        with st.spinner("Mencari chunk lalu bertanya ke Gemini..."):
            hasil = cari(pertanyaan, vec, k)
            prompt = buat_prompt(pertanyaan, chunks, hasil)
            try:
                jawaban = (generate(prompt, temperature=0.0, model=MODEL) or "").strip()
            except Exception as e:
                galat = str(e)

        if galat:
            st.error("Gagal memanggil Gemini (mungkin kuota harian habis).")
            st.code(galat[:300])
        else:
            st.subheader("Jawaban")
            if "tidak ada di dokumen" in jawaban.lower():
                st.warning(jawaban)
            else:
                st.success(jawaban)

            st.subheader("Sumber")
            for i, skor in hasil:
                with st.expander(f"chunk {i} | skor {skor:.3f}"):
                    st.write(chunks[i])

            with st.expander("Lihat prompt lengkap yang dikirim ke Gemini"):
                st.code(prompt)

st.caption(f"Model jawaban: {MODEL}, temperature 0. Total chunk: {len(chunks)}.")