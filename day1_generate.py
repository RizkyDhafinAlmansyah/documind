import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODEL = "gemini-3.5-flash"

def generate(prompt, temperature=0.0, top_p=0.95, max_tokens=2000,
             retries=4, model=MODEL, seed=None):
    for attempt in range(retries):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    seed=seed,
                    temperature=temperature,
                    top_p=top_p,
                    max_output_tokens=max_tokens,
                ),
            )
            return resp.text
        except Exception as e:
            if attempt == retries - 1:
                raise
            wait = 2 ** attempt
            print(f"Error ({type(e).__name__}), coba lagi dalam {wait}s...")
            time.sleep(wait)

if __name__ == "__main__":
    prompt = "Beri satu nama kedai kopi di Semarang. Jawab hanya nama, tanpa penjelasan."

    configs = [
        # (model, temperature, top_p, seed)
        ("gemini-3.5-flash-lite", 0.0, 0.95, None),
        ("gemini-3.5-flash",      0.0, 0.95, None),
        ("gemini-3.5-flash",      0.0, 0.95, 42),
        ("gemini-3.5-flash",      1.5, 0.95, 42),
        ("gemini-3.5-flash",      1.5, 0.3,  42),
    ]

    for model, t, p, s in configs:
        print(f"\n=== {model} | T={t} | top_p={p} | seed={s} ===")
        hasil = [generate(prompt, temperature=t, top_p=p, model=model, seed=s)
                 for _ in range(5)]
        for h in hasil:
            print(h)
        print(f"Jawaban unik: {len(set(hasil))} dari 5")