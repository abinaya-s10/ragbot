# RAG Bot

A Python chatbot that answers questions from my own documents.

## How it works
Splits text into chunks, finds relevant ones using embeddings,
and sends them to Gemini to generate the answer.

## Run
```
pip install sentence-transformers numpy google-genai
```
Set the `GEMINI_API_KEY` environment variable, then:
```
python bot.py
```
