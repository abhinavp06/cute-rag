import httpx

LLM_URL="http://localhost:11434/api/chat"
LLM_MODEL="llama3.2:3b"
LLM_EMBEDDING_URL="http://localhost:11434/api/embed"
LLM_EMBEDDING_MODEL="nomic-embed-text"

def embed(text):
    payload = {"model": LLM_EMBEDDING_MODEL, "input": text}
    response = httpx.post(LLM_EMBEDDING_URL, json=payload, timeout=120.0)
    response.raise_for_status()

    return response.json()["embeddings"][0]

def chat(messages):
    payload = {"model":LLM_MODEL, "messages": messages, "stream": False}
    response = httpx.post(LLM_URL, json=payload, timeout=120.0)
    response.raise_for_status()

    return response.json()["message"]["content"]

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
    main()
except (KeyboardInterrupt, EOFError):
    print("\nBye!")