import json
import sys
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

LLM_URL="http://localhost:11434/api/chat"
LLM_MODEL="llama3.2:3b"
LLM_EMBEDDING_URL="http://localhost:11434/api/embed"
LLM_EMBEDDING_MODEL="nomic-embed-text"
DOCS_DIR=Path("docs")
STORE_PATH=Path("store.json")
EVAL_PATH=Path("eval.json")
SYSTEM_MESSAGE={"role": "system", "content": "Answer using only the provided context. If the answer isn't there, say you don't know."}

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
    payload = {"model":LLM_MODEL, "messages": messages, "stream": False, "options": {"temperature": 0}}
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

def rewrite(question, messages):
    if len(messages) == 1:
        return question

    history = "\n".join(f"{m['role']}: {m['content']}" for m in messages[1:])
    return chat([
        {"role": "system", "content": "Rewrite the user's last question so it makes sense on its own, using the conversation to replace words like 'it' or 'that'. If it already makes sense on its own, return it unchanged. Do not answer it. Return only the question."},
        {"role": "user", "content": f"Conversation:\n{history}\n\nLast question: {question}"},
    ])

def answer(question, messages):
    search_query = rewrite(question, messages)
    results = search(search_query)
    context = "\n\n".join(entry["text"] for score, entry in results)
    prompt = f"Context:\n{context}\n\nQuestion: {question}"

    model_res = chat(messages + [{"role": "user", "content": prompt}])
    return model_res, search_query, results

def evaluate():
    cases = json.loads(EVAL_PATH.read_text())
    hits = 0
    for case in cases:
        search_query = rewrite(case["question"], [SYSTEM_MESSAGE] + case["history"])
        results = search(search_query)
        headings = [entry["text"].splitlines()[0] for score, entry in results]

        passed = case["expected"] in headings
        if passed:
            hits += 1

        print(f"{'PASS' if passed else 'FAIL'}  {case['question']}")
        if search_query != case["question"]:
            print(f"      searched: {search_query}")
        if not passed:
            print(f"      expected: {case['expected']}")
            print(f"      found:    {', '.join(headings)}")

    print(f"\nhit rate: {hits}/{len(cases)}")

def main():
    messages = [SYSTEM_MESSAGE]
    while True:
        question = input("USER-> ")
        if question.strip().lower() == "exit":
            break

        model_res, search_query, results = answer(question, messages)
        messages.append({"role": "user", "content": question})
        messages.append({"role": "assistant", "content": model_res})

        print(f"\nMODEL-> {model_res}\n")
        print(f"SEARCHED-> {search_query}")
        print("SOURCES->")
        for score, entry in results:
            heading = entry["text"].splitlines()[0]
            print(f"  {score:.2f}  {entry['source']}: {heading}")
        print()

app = FastAPI()

class Ask(BaseModel):
    question: str
    history: list[dict]

@app.get("/")
def page():
    return FileResponse("index.html")

@app.post("/api/chat")
def api_chat(ask: Ask):
    model_res, search_query, results = answer(ask.question, [SYSTEM_MESSAGE] + ask.history)

    sources = []
    for score, entry in results:
        heading = entry["text"].splitlines()[0]
        sources.append({"score": score, "source": entry["source"], "heading": heading})

    return {"answer": model_res, "searched": search_query, "sources": sources}

try:
    if "ingest" in sys.argv:
        ingest()
    elif "eval" in sys.argv:
        evaluate()
    elif "serve" in sys.argv:
        uvicorn.run(app, host="127.0.0.1", port=8000)
    else:
        main()
except (KeyboardInterrupt, EOFError):
    print("\nBye!")