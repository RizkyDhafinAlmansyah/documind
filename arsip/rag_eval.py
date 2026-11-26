import numpy as np
from rag_manual import baca_file, chunk_text
from rag_search import embed, normalisasi

teks = baca_file("data/01_evaluasi_retrieval_bersih.txt")
chunks = chunk_text(teks, chunk_size=800, overlap=100)
vec_chunks = np.load("vec_baseline.npy")

# (pertanyaan, kutipan yang HARUS ada di chunk yang benar)
soal = [
    ("Tiga metode retrieval apa yang dibandingkan?",
     ["membandingkan tiga metode retrieval",
      "Tiga pendekatan retrieval berhasil dirancang yaitu TF-IDF sebagai pendekatan leksikal",
      "Tabel 1. Hasil Evaluasi Kinerja Metode Retrieval"]),
    ("Metrik apa yang dipakai untuk evaluasi?",
     ["Recall@1, Recall@3, Recall@5, dan MRR"]),
    ("Metode mana yang MRR-nya tertinggi?",
     ["0.7233"]),
    ("Metode retrieval mana yang tidak memakai representasi vektor embedding?",
     ["Metode leksikal menggunakan pembobotan term dan pencocokan kata",
      "TF-IDF sebagai pendekatan leksikal, Semantic retrieval berbasis vector embedding",
      "pendekatan leksikal berbasis term frequency–inverse document frequency"]),
]

def rapikan(s):
    return " ".join(s.split())

peringkat = []
for q, daftar_kutipan in soal:
    relevan = {i for i, c in enumerate(chunks)
               if any(rapikan(k) in rapikan(c) for k in daftar_kutipan)}
    qv = normalisasi(embed([q], "RETRIEVAL_QUERY"))[0]
    urutan = list(np.argsort(-(vec_chunks @ qv)))
    rank = next(r + 1 for r, i in enumerate(urutan) if i in relevan)
    peringkat.append(rank)
    print(f"{q}\n   chunk benar: {sorted(relevan)} | peringkat chunk benar: {rank}")

n = len(peringkat)
for k in (1, 3, 5):
    print(f"Recall@{k}: {sum(r <= k for r in peringkat) / n:.3f}")
print(f"MRR: {sum(1 / r for r in peringkat) / n:.3f}")