import httpx

def main():
    url = "http://localhost:11434/api/chat"
    payload = {"model": "llama3.2:3b", "messages": [{"role": "user", "content": "your question"}], "stream": False}

    response = httpx.post(url, json=payload, timeout=120.0)
    response.raise_for_status()

    print(response.status_code)
    print(response.json()["message"]["content"])


main()