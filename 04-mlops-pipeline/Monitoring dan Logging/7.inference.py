"""
inference.py
Kirim request ke MLflow model server Titanic.
Jalankan: python inference.py
"""

import requests
import json
import time

URL = "http://127.0.0.1:5002/invocations"

# Contoh data Titanic (Pclass, Sex, Age, SibSp, Parch, Fare, Embarked)
samples = [
    [3, 1, 22.0, 1, 0, 7.25, 2],    # Not survived
    [1, 0, 38.0, 1, 0, 71.2833, 0], # Survived
    [2, 0, 26.0, 0, 0, 13.0, 2],    # Survived
]

headers = {"Content-Type": "application/json"}

payload = {
    "dataframe_split": {
        "columns": ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"],
        "data": samples
    }
}

print("="*50)
print("  INFERENCE - TITANIC MODEL")
print("="*50)

for i in range(5):
    try:
        start = time.time()
        response = requests.post(URL, headers=headers, data=json.dumps(payload))
        elapsed = time.time() - start

        print(f"\nRequest #{i+1}")
        print(f"  Status  : {response.status_code}")
        print(f"  Latency : {elapsed:.4f}s")
        print(f"  Response: {response.json()}")
        time.sleep(1)

    except Exception as e:
        print(f"Error: {e}")

print("\n✅ Inference selesai!")
