import re
from rag_manual import baca_file

def jadi_paragraf(teks):
    # pisahkan berdasarkan baris kosong, lalu satukan baris yang patah-patah
    hasil = []
    for p in re.split(r"\n\s*\n", teks):
        p = p.replace("-\n", "-")      # "masing-\nmasing" -> "masing-masing"
        p = " ".join(p.split())        # buang baris baru dan spasi ganda
        if p:
            hasil.append(p)
    return hasil

def pecah_kalimat(teks):
    kalimat = []
    for p in jadi_paragraf(teks):
        # titik/tanda tanya/seru + spasi + huruf besar = kalimat baru
        kalimat += re.split(r"(?<=[.!?])\s+(?=[A-Z])", p)
    return [k.strip() for k in kalimat if k.strip()]

def chunk_kalimat(teks, per_chunk=4, overlap=1):
    k = pecah_kalimat(teks)
    langkah = per_chunk - overlap
    chunks = []
    for mulai in range(0, len(k), langkah):
        chunks.append(" ".join(k[mulai : mulai + per_chunk]))
        if mulai + per_chunk >= len(k):
            break
    return chunks

if __name__ == "__main__":
    teks = baca_file("data/01_evaluasi_retrieval_bersih.txt")
    chunks = chunk_kalimat(teks, per_chunk=4, overlap=1)
    panjang = [len(c) for c in chunks]
    print("Jumlah chunk:", len(chunks))
    print("Panjang min / rata-rata / maks:", min(panjang), sum(panjang) // len(panjang), max(panjang))
    for i in (0, 1, 2):
        print(f"\n--- chunk {i} ({len(chunks[i])} karakter) ---\n{chunks[i]}")