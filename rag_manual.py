def baca_file(path):
    with open(path, encoding="utf-8") as f:
        return f.read()

def chunk_text(teks, chunk_size=800, overlap=100):
    chunks = []
    mulai = 0
    langkah = chunk_size - overlap
    while mulai < len(teks):
        potongan = teks[mulai : mulai + chunk_size].strip()
        if potongan:
            chunks.append(potongan)
        mulai += langkah
    return chunks

if __name__ == "__main__":
    teks = baca_file("data/01_evaluasi_retrieval_bersih.txt")
    chunks = chunk_text(teks, chunk_size=800, overlap=100)

    print("Panjang teks:", len(teks), "karakter")
    print("Jumlah chunk:", len(chunks))
    for i, c in enumerate(chunks[:3]):
        print(f"\n--- chunk {i} ({len(c)} karakter) ---")
        print(c)