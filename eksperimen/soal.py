# soal.py
# Aturan: sebuah chunk dianggap BENAR kalau orang yang hanya membaca
# chunk itu bisa menjawab pertanyaannya. Kutipan = bukti jawaban.

SOAL = [
    # --- 4 soal lama ---
    ("Tiga metode retrieval apa yang dibandingkan?",
     ["membandingkan tiga metode retrieval",
      "Tiga pendekatan retrieval berhasil dirancang yaitu TF-IDF sebagai pendekatan leksikal",
      "Tabel 1. Hasil Evaluasi Kinerja Metode Retrieval"]),
    ("Metrik apa yang dipakai untuk evaluasi?",
     ["Recall@1, Recall@3, Recall@5, dan MRR",
      "Penentuan metrik evaluasi dilakukan dengan memilih Recall@k dan MRR",
      "metrik Recall@k dan Mean Reciprocal Rank (MRR) ditetapkan sebagai indikator evaluasi"]),
    ("Metode mana yang MRR-nya tertinggi?",
     ["0.7233"]),
    ("Metode retrieval mana yang tidak memakai representasi vektor embedding?",
     ["Metode leksikal menggunakan pembobotan term dan pencocokan kata",
      "TF-IDF sebagai pendekatan leksikal, Semantic retrieval berbasis vector embedding",
      "pendekatan leksikal berbasis term frequency–inverse document frequency"]),

    # --- 8 soal baru ---
    ("Apa yang dimaksud dengan hallucination pada chatbot?",
     ["terdengar meyakinkan tetapi tidak sesuai dengan fakta atau sumber yang tersedia"]),
    ("Apa yang dimaksud dengan ranking ambiguity?",
     ["dokumen benar muncul tetapi tidak berada pada posisi pertama"]),
    ("Apa dampak ukuran dokumen yang terlalu besar pada retrieval?",
     ["Dokumen yang terlalu besar cenderung menghasilkan konteks yang umum"]),
    ("Berapa nilai MRR metode Semantic?",
     ["0.4408"]),
    ("Apakah dokumen domain khusus dipakai untuk melatih LLM?",
     ["bukan data pelatihan LLM"]),
    ("Apa keunggulan hybrid dibanding semantic retrieval?",
     ["Hybrid retrieval secara signifikan meningkatkan Recall@3 dan Recall@5"]),
    ("Alat apa yang disebut untuk mempercepat pencarian tetangga terdekat pada vektor?",
     ["FAISS untuk efisiensi nearest neighbor search"]),
    ("Apa yang paling menentukan keandalan chatbot RAG menurut penulis?",
     ["lebih ditentukan oleh kualitas penentuan peringkat konteks"]),
]