import re

src = "data/01_evaluasi_retrieval.txt"
dst = "data/01_evaluasi_retrieval_bersih.txt"

with open(src, encoding="utf-8") as f:
    teks = f.read()

# 1. potong daftar pustaka
teks = teks.split("REFERENSI")[0]

# 2. buang baris header berulang
pola_buang = ("JSAI : Journal", "Vol. 09", "E-ISSN", "DOI:")
baris_bersih = []
for baris in teks.splitlines():
    b = baris.strip()
    if b.startswith(pola_buang):
        continue
    if re.fullmatch(r"\d{3}", b):      # nomor halaman: 105, 106, ...
        continue
    baris_bersih.append(b)

hasil = "\n".join(baris_bersih)
hasil = re.sub(r"\n{3,}", "\n\n", hasil)   # rapikan baris kosong berlebih

with open(dst, "w", encoding="utf-8") as f:
    f.write(hasil)

print("Panjang sebelum:", len(teks), "| sesudah:", len(hasil))