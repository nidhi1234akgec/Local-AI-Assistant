import requests
import time
import psutil
import pandas as pd

API_URL = "http://127.0.0.1:8000/chat"

PROMPTS = [
    "What is Artificial Intelligence?",
    "Explain Machine Learning.",
    "What is Deep Learning?",
    "Who invented Python?",
    "What is FastAPI?",
    "Explain OOP concepts.",
    "What is a neural network?",
    "Difference between AI and ML.",
    "What is cloud computing?",
    "Explain recursion.",
    "What is a database?",
    "What is SQL?",
    "What is Big Data?",
    "Explain Hadoop.",
    "What is MapReduce?",
    "Explain operating systems.",
    "What is a process?",
    "What is a thread?",
    "Difference between TCP and UDP.",
    "Explain REST APIs.",
    "What is Docker?",
    "What is Kubernetes?",
    "Explain transformers in AI.",
    "What is LangChain?",
    "What is RAG?",
    "What is vector database?",
    "Explain embeddings.",
    "What is prompt engineering?",
    "What is reinforcement learning?",
    "Explain Large Language Models."
]

results = []

process = psutil.Process()

for i, prompt in enumerate(PROMPTS, start=1):

    print(f"Running Test {i}/30")

    memory_before = process.memory_info().rss / (1024 * 1024)

    start = time.time()

    response = requests.post(
        API_URL,
        json={"prompt": prompt}
    )

    end = time.time()

    if response.status_code != 200:
        print("FAILED:", response.text)
        continue

    data = response.json()

    memory_after = process.memory_info().rss / (1024 * 1024)

    output = data.get("response", "")

    latency = data["metrics"]["total_latency"]

    tps = data["metrics"]["tps"]

    ttft = data["metrics"]["ttft"]

    words = len(output.split())

    # Simple quality heuristic
    quality_score = min(words / 20, 1.0)

    results.append({
        "Prompt": prompt,
        "Latency": latency,
        "TTFT": ttft,
        "TPS": tps,
        "Memory_MB": memory_after - memory_before,
        "Output_Words": words,
        "Quality": quality_score
    })

df = pd.DataFrame(results)

df.to_csv("benchmark_mistral7b_results.csv", index=False)

print("\n===== SUMMARY =====")

print("Average Latency:",
      round(df["Latency"].mean(), 3))

print("Average TTFT:",
      round(df["TTFT"].mean(), 3))

print("Average TPS:",
      round(df["TPS"].mean(), 3))

print("Average Memory:",
      round(df["Memory_MB"].mean(), 3))

print("Average Quality:",
      round(df["Quality"].mean(), 3))

print("\nResults saved to benchmark_results.csv")