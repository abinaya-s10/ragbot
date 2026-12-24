from pathlib import Path
import streamlit as st
from sentence_transformers import SentenceTransformer
from google import genai

@st.cache_resource
def load():
    chunks = []
    for p in Path("docs").glob("*.txt"):
        words = p.read_text(encoding="utf-8").split()
        chunks += [" ".join(words[i:i+100]) for i in range(0, len(words), 80)]
    model = SentenceTransformer("all-MiniLM-L6-v2")
    vectors = model.encode(chunks, normalize_embeddings=True)
    return chunks, model, vectors, genai.Client()

chunks, model, vectors, client = load()

def answer(question):
    q = model.encode([question], normalize_embeddings=True)[0]
    context = "\n\n".join(chunks[i] for i in (vectors @ q).argsort()[::-1][:3])
    prompt = f"Answer only from this context, else say you don't know.\n{context}\nQuestion: {question}"
    for name in ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash"]:
        try:
            return client.interactions.create(model=name, input=prompt).output_text
        except Exception as e:
            print(name, e)
    return "Server busy, try again later."

st.title("My RAG Bot")
history = st.session_state.setdefault("history", [])
for role, text in history:
    st.chat_message(role).write(text)

if question := st.chat_input("Ask something"):
    st.chat_message("user").write(question)
    reply = answer(question)
    st.chat_message("assistant").write(reply)
    history += [("user", question), ("assistant", reply)]
