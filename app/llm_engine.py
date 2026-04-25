import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "mistral"

def ask_llm(prompt: str):
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.2,
                    "num_predict": 100   # 🔥 VERY IMPORTANT
                }
            },
            timeout=120   # 🔥 increase timeout
        )

        return response.json().get("response", "").strip()

    except Exception as e:
        return f"LLM Error: {str(e)}"