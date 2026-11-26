# DocuMind

Asisten tanya jawab (RAG) untuk satu paper ilmiah berbahasa Indonesia. Sistem mencari potongan teks yang relevan, lalu meminta Gemini menjawab **hanya dari potongan itu** dan menampilkan sumbernya.

Proyek belajar untuk memahami RAG dari dasar: pemotongan dokumen (chunking), embedding, pencarian, prompt, dan evaluasi. **[ISI: Dhafin, 26/11/2026, [tautan GitHub](https://github.com/RizkyDhafinAlmansyah?tab=repositories)]**

## Cara kerja

pertanyaan -> embedding -> cosine similarity ke vektor chunk -> ambil K chunk teratas
-> susun prompt (aturan + chunk + pertanyaan) -> Gemini (temperature 0) -> jawaban + sumber

## Stack
- Python, `google-genai` (Gemini API), NumPy, Streamlit
- Model generasi: `gemini-3.5-flash-lite`; embedding: `gemini-embedding-001`
- Nama model Gemini sering berubah. Cek daftar model terbaru dengan `list_models.py`.

## Dokumen sumber
Satu paper open access (CC BY-SA): *Evaluasi Metode Retrieval pada Chatbot Domain Khusus Berbasis RAG*, Asmaidin dan Cahyono Budy Santoso, JSAI, Vol. 9 No. 1, 2026 (Universitas Pembangunan Jaya).
Teks paper **tidak disertakan** di repo ini. Unduh dari situs jurnal dan simpan di `data/`.

## Cara menjalankan
1. `pip install -r requirements.txt`
2. Buat file `.env` berisi `GEMINI_API_KEY=...` (jangan di-commit)
3. Simpan teks paper di `data/01_evaluasi_retrieval.txt`, lalu `python clean_text.py`
4. `python bandingkan.py` (membuat file vektor `vec_kalimat.npy` untuk pertama kali)
5. `streamlit run app.py`

## Struktur
- Inti: `day1_generate.py`, `rag_manual.py`, `chunk_kalimat.py`, `rag_search.py`, `rag_jawab.py`, `app.py`
- Alat ukur: `soal.py`, `bandingkan.py`, `uji_tolak.py`, `uji_prompt.py`, `catat_uji.py`, `catat_uji_sulit.py`, `ringkas_uji.py`
- Sekali pakai: skrip pembantu lain

## Temuan
Semua temuan berasal dari satu paper dan jumlah soal kecil (sekitar 13 soal). Anggap sebagai petunjuk, bukan kesimpulan umum.

1. **Chunking.** Potong 800 karakter vs per kalimat (4 kalimat, overlap 1) pada 12 soal: MRR 0,79 vs 0,83, Recall@3 0,83 vs 1,00. Selisih kecil dan belum terbukti, tetapi chunk per kalimat jauh lebih mudah dibaca.
2. **Penilaian bisa menipu.** MRR naik dari 0,50 ke 0,875 hanya dengan memperluas kunci jawaban, tanpa mengubah mesin pencari. Aturan benar-salah dibekukan sebelum membandingkan strategi.
3. **Embedding menangkap topik, bukan negasi.** Kalimat berlawanan makna ("suka" vs "tidak suka") bernilai cosine 0,95. Pertanyaan bernegasi mengambil chunk yang salah di peringkat 1, tetapi LLM yang membaca beberapa chunk masih bisa menjawab benar.
4. **Penolakan.** Pada soal yang jawabannya tidak ada di dokumen (termasuk topik di luar paper dan detail yang tidak disebut), model menjawab "Tidak ada di dokumen" pada semua percobaan (sekitar 45).
5. **Over-refusal.** Soal berpremis salah kadang ditolak walau jawabannya ada: 7 dari 10, lalu 9 dari 10 pada prompt yang sama. Satu aturan tambahan di prompt (koreksi anggapan yang bertentangan dengan konteks) tidak merugikan, tetapi belum terbukti lebih baik.
6. **Nilai K.** K=1 gagal ketika chunk yang benar tidak terbawa (soal angka di tabel). K=3 dan K=5 tidak gagal pada soal yang diuji. K=5 cenderung membuat jawaban lebih panjang (rata-rata sekitar 87-97 karakter vs 69-73 pada K=1, dari dua kali jalan).
7. **Hasil LLM berubah antar-percobaan** walau temperature 0. Karena itu eksperimen diulang dan dilaporkan sebagai rentang.

## Keterbatasan
- Satu dokumen, soal sedikit, sebagian soal ditulis dengan bantuan AI.
- Cek jawaban sebagian memakai kata kunci kasar, belum penilaian manual penuh. **[ISI: kolom penilaian manualmu]**
- Teks dari PDF: tabel melebur dan struktur paragraf hilang.
- Belum dicoba: pencarian gabungan kata kunci + vektor, penambahan nama bab di chunk, model kedua.
- Demo berjalan lokal.

## Lisensi dan atribusi
Paper sumber berlisensi CC BY-SA. Kode di repo ini: **[ISI: pilih lisensi]**.