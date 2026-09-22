import requests

resp = requests.post(
    "http://localhost:7860/ask",
    json={"query": "What is Zepto delivery policy?"}
)
print(resp.json())
