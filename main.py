import json
import sys
from pathlib import Path

import httpx

LLM_URL="http://localhost:11434/api/chat"
LLM_MODEL="llama3.2:3b"
LLM_EMBEDDING_URL="http://localhost:11434/api/embed"
LLM_EMBEDDING_MODEL="nomic-embed-text"
DOCS_DIR=Path("docs")
STORE_PATH=Path("store.json")

def similarity(a, b):
    total = 0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total

def embed(text):
    payload = {"model": LLM_EMBEDDING_MODEL, "input": text}
    response = httpx.post(LLM_EMBEDDING_URL, json=payload, timeout=120.0)
    response.raise_for_status()

    return response.json()["embeddings"][0]

def search(question, top_k=3):
    store = json.loads(STORE_PATH.read_text())
    question_vector = embed("search_query: " + question)

    scored = []
    for entry in store:
        scored.append((similarity(question_vector, entry["vector"]), entry))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[:top_k]

def chat(messages):
    payload = {"model":LLM_MODEL, "messages": messages, "stream": False}
    response = httpx.post(LLM_URL, json=payload, timeout=120.0)
    response.raise_for_status()

    return response.json()["message"]["content"]

def ingest():
    store = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        for chunk in path.read_text().split("\n## "):
            chunk = chunk.strip()
            if len(chunk) < 50:
                continue
            vector = embed("search_document: " + chunk)
            store.append({"source": path.name, "text": chunk, "vector": vector})

    STORE_PATH.write_text(json.dumps(store))
    print(f"stored {len(store)} chunks")

def main():
    messages = [{"role": "user", "content": "Hello Ollama! How are you?"}]
    while True:
        model_res = chat(messages)
        messages.append({"role": "assistant", "content": model_res})
        print(f"\nMODEL-> {model_res}\n")
        i = input("USER-> ")
        if i.strip().lower() == "exit":
            break
        messages.append({"role": "user", "content": i})

try:
    if "ingest" in sys.argv:
        ingest()
    else:
        main()
except (KeyboardInterrupt, EOFError):
    print("\nBye!")