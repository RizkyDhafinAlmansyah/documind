rata = {}
cek = {}
for baris in open("hasil_uji.md", encoding="utf-8"):
    kolom = [c.strip() for c in baris.strip().strip("|").split("|")]
    if not kolom[0].isdigit():
        continue
    k, panjang, status = int(kolom[2]), int(kolom[4]), kolom[5]
    rata.setdefault(k, []).append(panjang)
    cek.setdefault(k, []).append(status)

for k in sorted(rata):
    p = rata[k]
    print(f"K={k}: rata-rata panjang {sum(p)/len(p):.0f} karakter dari {len(p)} jawaban")