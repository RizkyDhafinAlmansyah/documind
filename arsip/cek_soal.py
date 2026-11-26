import numpy as np
from rag_manual import baca_file
from chunk_kalimat import chunk_kalimat
from rag_search import embed, normalisasi
from soal import SOAL

NOMOR = 4          # ganti angka ini untuk soal lain (1 sampai 12)

teks = baca_file("data/01_evaluasi_retrieval_bersih.txt")
chunks = chunk_kalimat(teks, per_chunk=4, overlap=1)
vec = np.load("vec_kalimat.npy")

q, kutipan = SOAL[NOMOR - 1]
print("SOAL:", q)
qv = normalisasi(embed([q], "RETRIEVAL_QUERY"))[0]
skor = vec @ qv
for i in np.argsort(-skor)[:3]:
    print(f"\n=== chunk {i} | skor {skor[i]:.3f} ===\n{chunks[i]}")
    print(chunks[30]); print("-----"); print(chunks[39])