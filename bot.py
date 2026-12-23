from pathlib import Path
from sentence_transformers import SentenceTransformer
from google import genai

docs = [p.read_text(encoding="utf-8")
        for p in Path("docs").glob("*.txt")]

def chunk(text, size=100, overlap=20):
    words = text.split()
    return [" ".join(words[i:i + size])
            for i in range(0, len(words), size - overlap)]

chunks = [c for text in docs for c in chunk(text)]
model = SentenceTransformer("all-MiniLM-L6-v2")
vectors = model.encode(chunks, normalize_embeddings=True)
client = genai.Client()

def search(question, k=3):
    q = model.encode([question], normalize_embeddings=True)[0]
    best = (vectors @ q).argsort()[::-1][:k]
    return "\n\n".join(chunks[i] for i in best)

def ask(prompt):
    for name in ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash"]:
        try:
            return client.interactions.create(
                model=name, input=prompt).output_text
        except Exception as e:
            print(name, "failed:", e)
    return "Server busy. Konja neram kazhichu try pannunga."

while True:
    question = input("\nYou: ")
    if question.lower() == "exit":
        break
    print("Bot:", ask(f"""Answer using only this context.
If the answer is not there, say you don't know.

Context:
{search(question)}

Question: {question}"""))