import time
import numpy as np
from rag_manual import baca_file
from chunk_kalimat import chunk_kalimat
from rag_search import embed, normalisasi
from rag_jawab import buat_prompt
from day1_generate import generate

MODEL = "gemini-3.5-flash-lite"
teks = baca_file("data/01_evaluasi_retrieval_bersih.txt")
chunks = chunk_kalimat(teks, per_chunk=4, overlap=1)
vec = np.load("vec_kalimat.npy")

for i in (10, 6, 38):
    print(f"\n=== chunk {i} ===\n{chunks[i]}")

asli = "Apakah GastroBot merupakan chatbot medis yang dirancang khusus untuk penyakit jantung?"
VARIAN = [
    asli,
    "GastroBot dirancang khusus untuk penyakit apa?",
]

qv = normalisasi(embed([asli], "RETRIEVAL_QUERY"))[0]
skor = vec @ qv
hasil = [(int(i), float(skor[i])) for i in np.argsort(-skor)[:3]]
print("\nchunk yang dikirim:", [i for i, _ in hasil])

for q in VARIAN:
    benar = 0
    for n in range(10):
        jwb = generate(buat_prompt(q, chunks, hasil), temperature=0.0, model=MODEL).strip()
        benar += "pencernaan" in jwb.lower()
        time.sleep(5)
    print(f"{q}\n  jawaban benar: {benar} dari 10")