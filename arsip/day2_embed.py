import os
import numpy as np
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

EMBED_MODEL = "gemini-embedding-001"

def embed(texts):
    res = client.models.embed_content(model=EMBED_MODEL, contents=texts)
    return np.array([e.values for e in res.embeddings])

def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

if __name__ == "__main__":
    kalimat = [
    "Kucing itu suka tidur di sofa.",
    "Kucing itu tidak suka tidur di sofa.",
    "Saya Kelaparan.",
    "I am very hungry.",
    "Anjing mengejar kucing.",
    "Kucing mengejar anjing.",
    ]
    v = embed(kalimat)
    print("negasi   :", cosine(v[0], v[1]))
    print("terjemah :", cosine(v[2], v[3]))
    print("urutan   :", cosine(v[4], v[5]))
