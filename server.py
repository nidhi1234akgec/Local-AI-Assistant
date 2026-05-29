from fastapi import FastAPI
from pydantic import BaseModel
import requests
import time
import json

app = FastAPI()

OLLAMA_URL = "http://localhost:11434/api/generate"


# 📦 Input schema
class Prompt(BaseModel):
    prompt: str


# 📦 Output schema
class LLMResponse(BaseModel):
    answer: str
    confidence: float


# 🤖 call model with strong JSON forcing prompt
def call_model(user_prompt: str):

    prompt = f"""
IMPORTANT: You MUST return ONLY valid JSON.

Return format:
{{
  "answer": "string",
  "confidence": 0.0 to 1.0
}}

Question: {user_prompt}
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": "mistral:7b",
            "prompt": prompt,
            "stream": False,
            "temperature": 0.3
        }
    )

    data = response.json()

    # Handle Ollama errors safely
    if "error" in data:
        return json.dumps({
            "answer": f"Ollama Error: {data['error']}",
            "confidence": 0.0
        })

    return data["response"]

# 🧠 helper: extract JSON safely
def extract_json(text):

    if isinstance(text, dict):
        text = json.dumps(text)

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1:
        return None

    return text[start:end + 1]


@app.post("/chat")
def chat(data: Prompt):

    start_time = time.time()

    parsed = None
    raw_output = ""

    # 🔁 retry mechanism (2 attempts with different prompt strength)
    for attempt in range(2):

        # 🧠 NORMAL PROMPT (first attempt)
        if attempt == 0:
            user_prompt = data.prompt

        # 🔥 STRICTER PROMPT (retry attempt)
        else:
            user_prompt = f"""
YOU FAILED PREVIOUSLY.

NOW YOU MUST STRICTLY FOLLOW RULES.

NO TEXT. NO EXPLANATION. NO GREETING.

RETURN ONLY JSON:

{{
  "answer": "short precise answer",
  "confidence": 0.0
}}

QUESTION:
{data.prompt}
"""

        raw_output = call_model(user_prompt)

        print(f"\n================ RAW OUTPUT (attempt {attempt+1}) ================\n")
        print(raw_output)
        print("\n===============================================================\n")

        try:
            json_data = json.loads(raw_output)
            parsed = LLMResponse(**json_data)
            break

        except Exception as e:
            print("\n❌ JSON parse failed:", str(e))

            clean_json = extract_json(raw_output)

            print("\n================ CLEAN JSON ================\n")
            print(clean_json)
            print("\n===========================================\n")

            try:
                if clean_json:
                    json_data = json.loads(clean_json)
                    parsed = LLMResponse(**json_data)
                    break
            except Exception as e2:
                print("\n❌ Extracted JSON parse failed:", str(e2))
                parsed = None

    end_time = time.time()

    # ⏱️ metrics
    total_latency = end_time - start_time
    ttft = total_latency

    if parsed:
        token_count = len(parsed.answer.split())
        tps = token_count / total_latency if total_latency > 0 else 0
    else:
        tps = 0

    if parsed is None:
        return {
            "response": "Model failed to generate valid structured JSON even after strict retry.",
            "metrics": {
                "total_latency": total_latency,
                "ttft": ttft,
                "tps": tps
            }
        }

    return {
        "response": parsed.answer,
        "confidence": parsed.confidence,
        "metrics": {
            "total_latency": total_latency,
            "ttft": ttft,
            "tps": tps
        }
    }



