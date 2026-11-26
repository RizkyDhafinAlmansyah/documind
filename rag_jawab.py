import time
import numpy as np
from rag_manual import baca_file
from chunk_kalimat import chunk_kalimat
from rag_search import embed, normalisasi
from day1_generate import generate

MODEL = "gemini-3.5-flash-lite"
K = 3   # berapa chunk yang dikirim ke Gemini

def siapkan():
    teks = baca_file("data/01_evaluasi_retrieval_bersih.txt")
    chunks = chunk_kalimat(teks, per_chunk=4, overlap=1)
    vec = np.load("vec_kalimat.npy")
    assert len(chunks) == len(vec), "chunk dan vektor tidak cocok, hapus vec_kalimat.npy"
    return chunks, vec

def cari(pertanyaan, vec, k=K):
    qv = normalisasi(embed([pertanyaan], "RETRIEVAL_QUERY"))[0]
    skor = vec @ qv
    urut = np.argsort(-skor)[:k]
    return [(int(i), float(skor[i])) for i in urut]

def buat_prompt(pertanyaan, chunks, hasil_cari):
    konteks = "\n\n".join(f"[chunk {i}] {chunks[i]}" for i, _ in hasil_cari)
    return (
        "Kamu asisten yang menjawab pertanyaan HANYA berdasarkan KONTEKS di bawah.\n"
        "Aturan:\n"
        "1. Jika jawaban tidak ada di konteks, jawab persis: Tidak ada di dokumen.\n"
        "2. Jangan menambah informasi dari luar konteks.\n"
        "3. Sebutkan sumber dengan nomor chunk, contoh: [chunk 5].\n"
        "4. Jawab singkat dalam bahasa Indonesia.\n"
        "5. Jika pertanyaan memuat anggapan yang bertentangan dengan konteks, koreksi anggapan itu lalu jawab berdasarkan konteks.\n\n"
        f"KONTEKS:\n{konteks}\n\n"
        f"PERTANYAAN: {pertanyaan}\n"
        "JAWABAN:"
    )

def jawab(pertanyaan, chunks, vec):
    hasil = cari(pertanyaan, vec)
    prompt = buat_prompt(pertanyaan, chunks, hasil)
    return generate(prompt, temperature=0.0, model=MODEL), hasil

if __name__ == "__main__":
    chunks, vec = siapkan()
    uji = [
        "Metode mana yang MRR-nya tertinggi?",
        "Apa yang dimaksud dengan ranking ambiguity?",
        "Metode retrieval mana yang tidak memakai representasi vektor embedding?",
        "Berapa biaya berlangganan API Gemini per bulan untuk chatbot Orion Assistant?",
    ]
    for p in uji:
        jwb, hasil = jawab(p, chunks, vec)
        print("\nPERTANYAAN:", p)
        print("CHUNK:", [(i, round(s, 3)) for i, s in hasil])
        print("JAWABAN:", jwb)
        time.sleep(5)   # jeda supaya tidak melewati batas per menit