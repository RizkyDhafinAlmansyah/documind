import numpy as np
from rag_manual import baca_file
from chunk_kalimat import chunk_kalimat
from rag_search import embed, normalisasi

teks = baca_file("data/01_evaluasi_retrieval_bersih.txt")
chunks = chunk_kalimat(teks, per_chunk=4, overlap=1)
vec = np.load("vec_kalimat.npy")

q = "Metrik apa yang dipakai untuk evaluasi?"
qv = normalisasi(embed([q], "RETRIEVAL_QUERY"))[0]
skor = vec @ qv
for i in np.argsort(-skor)[:5]:
    print(f"\n=== chunk {i} | skor {skor[i]:.3f} ===\n{chunks[i]}")
print("\n=== chunk 23 (kunci jawaban) ===\n", chunks[23])