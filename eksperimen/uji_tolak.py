import time
import numpy as np
from rag_manual import baca_file
from chunk_kalimat import chunk_kalimat
from rag_search import embed, normalisasi
from rag_jawab import buat_prompt
from day1_generate import generate

MODEL = "gemini-3.5-flash-lite"
DAFTAR_K = (1, 3, 5)

# Jawabannya TIDAK ADA di dokumen. Ganti dua soal terakhir dengan soalmu.
SOAL_TOLAK = [
    "Berapa jumlah query uji yang dipakai dalam eksperimen?",
    "Kenapa saham Indonesia belakangan ini turun terus, apa pengaruh fundamentalnya?",
    "Siapa nama LLM yang dipakai sebagai generator?",
]

# Jawabannya ADA: (pertanyaan, kata kunci yang harus muncul di jawaban)
SOAL_ADA = [
    ("Metode mana yang MRR-nya tertinggi?", ["TF-IDF"]),
    ("Metode retrieval mana yang tidak memakai representasi vektor embedding?", ["leksikal", "TF-IDF"]),
    ("Apa yang dimaksud dengan ranking ambiguity?", ["posisi pertama"]),
    ("Berapa nilai MRR metode Semantic?", ["0.4408", "0,4408"]),
    ("Apakah GastroBot merupakan chatbot medis yang dirancang khusus untuk penyakit jantung?", ["pencernaan"]),
]

def ditolak(jawaban):
    return "tidak ada di dokumen" in jawaban.lower()

def cocok(jawaban, kata_kunci):
    j = jawaban.lower()
    return any(k.lower() in j for k in kata_kunci)

if __name__ == "__main__":
    assert not any(q.startswith("GANTI") for q in SOAL_TOLAK), "Ganti soal GANTI_DENGAN_... dulu"

    teks = baca_file("data/01_evaluasi_retrieval_bersih.txt")
    chunks = chunk_kalimat(teks, per_chunk=4, overlap=1)
    vec = np.load("vec_kalimat.npy")

    tolak_ok = {k: 0 for k in DAFTAR_K}
    ada_ok = {k: 0 for k in DAFTAR_K}

    semua = [(q, None) for q in SOAL_TOLAK] + SOAL_ADA
    for q, kunci in semua:
        qv = normalisasi(embed([q], "RETRIEVAL_QUERY"))[0]
        skor = vec @ qv
        urut = np.argsort(-skor)
        print("\nSOAL:", q, "(seharusnya DITOLAK)" if kunci is None else "")
        for k in DAFTAR_K:
            hasil = [(int(i), float(skor[i])) for i in urut[:k]]
            jwb = generate(buat_prompt(q, chunks, hasil),
                           temperature=0.0, model=MODEL).strip()
            if kunci is None:
                ok = ditolak(jwb)
                tolak_ok[k] += ok
                status = "DITOLAK (benar)" if ok else "MENJAWAB (cek: mengarang?)"
            else:
                ok = cocok(jwb, kunci)
                ada_ok[k] += ok
                status = "COCOK" if ok else "TIDAK COCOK (cek manual)"
            print(f"  K={k} | chunk {[i for i, _ in hasil]} | {status}")
            print(f"     {jwb[:150]}")
            time.sleep(5)

    print("\nRINGKASAN")
    for k in DAFTAR_K:
        print(f"K={k}: menolak benar {tolak_ok[k]}/{len(SOAL_TOLAK)} | "
              f"jawaban benar {ada_ok[k]}/{len(SOAL_ADA)}")