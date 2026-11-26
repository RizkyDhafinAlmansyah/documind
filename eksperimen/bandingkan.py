import os
import numpy as np
from soal import SOAL
from rag_manual import baca_file, chunk_text
from chunk_kalimat import chunk_kalimat
from rag_search import embed, normalisasi


def rapikan(s):
    return " ".join(s.split())

def ambil_vektor(chunks, cache):
    if os.path.exists(cache):
        return np.load(cache)
    v = normalisasi(embed(chunks, "RETRIEVAL_DOCUMENT"))
    np.save(cache, v)
    return v

def evaluasi(nama, chunks, vec):
    print(f"\n===== {nama} | {len(chunks)} chunk =====")
    peringkat = []
    for q, kutipan in SOAL:
        relevan = {i for i, c in enumerate(chunks)
                   if any(rapikan(k) in rapikan(c) for k in kutipan)}
        if not relevan:
            print("PERINGATAN, tidak ada chunk yang memuat kutipan soal:", q)
            continue
        qv = normalisasi(embed([q], "RETRIEVAL_QUERY"))[0]
        urutan = list(np.argsort(-(vec @ qv)))
        r = next(n + 1 for n, i in enumerate(urutan) if i in relevan)
        peringkat.append(r)
        print(f"peringkat {r} | chunk benar {sorted(relevan)} | {q[:55]}")
    n = len(peringkat)
    for k in (1, 3, 5):
        print(f"Recall@{k}: {sum(r <= k for r in peringkat) / n:.3f}")
    print(f"MRR: {sum(1 / r for r in peringkat) / n:.3f}")
    print(f"Soal yang dinilai: {n} dari {len(SOAL)}")

if __name__ == "__main__":
    teks = baca_file("data/01_evaluasi_retrieval_bersih.txt")

    lama = chunk_text(teks, chunk_size=800, overlap=100)
    evaluasi("BASELINE (800 karakter)", lama, ambil_vektor(lama, "vec_baseline.npy"))

    baru = chunk_kalimat(teks, per_chunk=4, overlap=1)
    evaluasi("PER KALIMAT (4 kalimat)", baru, ambil_vektor(baru, "vec_kalimat.npy"))