from pypdf import PdfReader

pdf_path = "paper4.pdf"                 # ganti dengan nama file PDF-mu
out_path = "data/01_evaluasi_retrieval.txt"

reader = PdfReader(pdf_path)
teks = []
for i, halaman in enumerate(reader.pages):
    teks.append(halaman.extract_text() or "")

with open(out_path, "w", encoding="utf-8") as f:
    f.write("\n\n".join(teks))

print("Selesai. Jumlah halaman:", len(reader.pages))