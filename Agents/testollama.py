import time
from langchain_ollama import ChatOllama

models = ["llama3.1:8b", "qwen2.5:7b"]

for model_name in models:
    print(f"Testing {model_name}...")
    start = time.perf_counter()
    try:
        llm = ChatOllama(model=model_name, temperature=0, num_ctx=4096)
        response = llm.invoke("hi")
        elapsed = time.perf_counter() - start
        print(f"Response ({elapsed:.2f}s): {response.content}\n")
    except Exception as e:
        elapsed = time.perf_counter() - start
        print(f"Error after {elapsed:.2f}s: {e}\n")