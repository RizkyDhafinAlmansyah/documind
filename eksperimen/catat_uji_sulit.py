import time
import numpy as np
from rag_search import embed, normalisasi
from rag_jawab import siapkan, buat_prompt
from day1_generate import generate

MODEL = "gemini-3.5-flash-lite"
DAFTAR_K = (1, 3, 5)

# (pertanyaan, kata kunci yang diharapkan di jawaban; None = harus ditolak)
SOAL = [
    ("Metode mana yang MRR-nya tertinggi?", ["TF-IDF"]),
    ("Apa kesimpulan utama paper ini?", ["ranking ambiguity", "peringkat"]),
    ("Jelaskan perbedaan TF-IDF dan semantic retrieval.", ["pembobotan", "vektor"]),
]

def bersih(s):
    return " ".join(s.split()).replace("|", "/")

if __name__ == "__main__":
    chunks, vec = siapkan()
    baris = []
    nomor = 0
    for q, kunci in SOAL:
        qv = normalisasi(embed([q], "RETRIEVAL_QUERY"))[0]
        skor = vec @ qv
        urut = np.argsort(-skor)
        for k in DAFTAR_K:
            nomor += 1
            hasil = [(int(i), float(skor[i])) for i in urut[:k]]
            try:
                jwb = (generate(buat_prompt(q, chunks, hasil),
                                temperature=0.0, model=MODEL) or "").strip()
            except Exception as e:
                jwb = f"ERROR: {str(e)[:80]}"
            tolak = "tidak ada di dokumen" in jwb.lower()
            if jwb.startswith("ERROR"):
                auto = "ERROR"
            elif kunci is None:
                auto = "ditolak" if tolak else "CEK: menjawab"
            else:
                ok = any(x.lower() in jwb.lower() for x in kunci)
                auto = "cocok" if ok else "CEK: tidak cocok"
            daftar_chunk = ",".join(str(i) for i, _ in hasil)
            baris.append(f"| {nomor} | {bersih(q)[:45]} | {k} | {daftar_chunk} | "
                         f"{len(jwb)} | {auto} | {bersih(jwb)[:160]} | ? | ? |")
            print(nomor, "K =", k, "|", auto)
            time.sleep(5)

    kepala = ("| No | Pertanyaan | K | Chunk | Panjang | Cek otomatis | Jawaban | Benar? | Sumber memuat jawaban? |\n"
              "|---|---|---|---|---|---|---|---|---|")
    with open("hasil_uji_sulit.md", "w", encoding="utf-8") as f:
        f.write(kepala + "\n" + "\n".join(baris) + "\n")
    print("\nSelesai. Buka hasil_uji.md")