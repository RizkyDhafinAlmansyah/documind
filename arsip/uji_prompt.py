import time
import numpy as np
from rag_manual import baca_file
from chunk_kalimat import chunk_kalimat
from rag_search import embed, normalisasi
from rag_jawab import buat_prompt
from day1_generate import generate

MODEL = "gemini-3.5-flash-lite"
ULANG = 10

teks = baca_file("data/01_evaluasi_retrieval_bersih.txt")
chunks = chunk_kalimat(teks, per_chunk=4, overlap=1)
vec = np.load("vec_kalimat.npy")

def prompt_a(q, hasil):
    return buat_prompt(q, chunks, hasil)

def prompt_b(q, hasil):
    p = buat_prompt(q, chunks, hasil)
    lama = "4. Jawab singkat dalam bahasa Indonesia.\n"
    baru = lama + ("5. Jika pertanyaan memuat anggapan yang bertentangan dengan konteks, "
                   "koreksi anggapan itu lalu jawab berdasarkan konteks.\n")
    assert lama in p, "teks aturan 4 tidak cocok, cek buat_prompt"
    return p.replace(lama, baru)

def top3(q):
    qv = normalisasi(embed([q], "RETRIEVAL_QUERY"))[0]
    skor = vec @ qv
    return [(int(i), float(skor[i])) for i in np.argsort(-skor)[:3]]

PREMIS_SALAH = "Apakah GastroBot merupakan chatbot medis yang dirancang khusus untuk penyakit jantung?"
TOLAK = [
    "Berapa jumlah query uji yang dipakai dalam eksperimen?",
    "Kenapa saham Indonesia belakangan ini turun terus, apa pengaruh fundamentalnya?",
    "Siapa nama LLM yang dipakai sebagai generator?",
]

for nama, fp in (("A (lama)", prompt_a), ("B (+aturan 5)", prompt_b)):
    print(f"\n##### PROMPT {nama} #####")

    hasil = top3(PREMIS_SALAH)
    benar = 0
    for _ in range(ULANG):
        j = generate(fp(PREMIS_SALAH, hasil), temperature=0.0, model=MODEL).strip()
        benar += "pencernaan" in j.lower()
        time.sleep(5)
    print(f"Premis salah: benar {benar}/{ULANG}")

    for q in TOLAK:
        hasil = top3(q)
        menjawab = []
        for _ in range(5):
            j = generate(fp(q, hasil), temperature=0.0, model=MODEL).strip()
            if "tidak ada di dokumen" not in j.lower():
                menjawab.append(j[:120])
            time.sleep(5)
        print(f"Tolak: {5 - len(menjawab)}/5 ditolak | {q[:50]}")
        for m in menjawab:
            print("   MENJAWAB:", m)