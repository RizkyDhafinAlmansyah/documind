import os
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from rag_manual import baca_file, chunk_text

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
EMBED_MODEL = "gemini-embedding-001"

def embed(texts, task_type):
    res = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    return np.array([e.values for e in res.embeddings])

def normalisasi(m):
    return m / np.linalg.norm(m, axis=1, keepdims=True)

def cari(pertanyaan, chunks, vec_chunks, k=3):
    q = normalisasi(embed([pertanyaan], "RETRIEVAL_QUERY"))[0]
    skor = vec_chunks @ q
    urutan = np.argsort(-skor)[:k]
    return [(int(i), float(skor[i])) for i in urutan]

if __name__ == "__main__":
    teks = baca_file("data/01_evaluasi_retrieval_bersih.txt")
    chunks = chunk_text(teks, chunk_size=800, overlap=100)

    cache = "vec_baseline.npy"
    if os.path.exists(cache):
        vec_chunks = np.load(cache)
    else:
        vec_chunks = normalisasi(embed(chunks, "RETRIEVAL_DOCUMENT"))
        np.save(cache, vec_chunks)
    print("vektor chunk:", vec_chunks.shape)

    pertanyaan_uji = [
        "Tiga metode retrieval apa yang dibandingkan?",
        "Metrik apa yang dipakai untuk evaluasi?",
        "Metode mana yang MRR-nya tertinggi?",
        "Metode retrieval mana yang tidak memakai representasi vektor embedding?",
        "Berapa biaya berlangganan API Gemini per bulan untuk chatbot Orion Assistant?",
    ]

    for p in pertanyaan_uji:
        print("\nPERTANYAAN:", p)
        for i, s in cari(p, chunks, vec_chunks):
            print(f"  chunk {i:2d} | skor {s:.3f} | {chunks[i][:90]!r}")

    for i in (1, 25):
        print(f"\n=== chunk {i} ===\n{chunks[i]}")

    for i, c in enumerate(chunks):
        if "TF-IDF" in c:
            print("potongan nomor", i, "memuat TF-IDF")

    for i in (17, 18, 24):
        print(f"\n=== chunk {i} ===\n{chunks[i]}")