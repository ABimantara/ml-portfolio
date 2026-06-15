"""
3.prometheus_exporter.py
Eksporter metrik Prometheus untuk monitoring ML model Titanic.
"""

import time
import random
import requests
import json
from prometheus_client import start_http_server, Counter, Histogram, Gauge

REQUEST_COUNT = Counter('ml_request_total', 'Total jumlah request ke model')
SUCCESS_COUNT = Counter('ml_request_success_total', 'Total jumlah request sukses')
FAILURE_COUNT = Counter('ml_request_failure_total', 'Total jumlah request gagal')
REQUEST_LATENCY = Histogram('ml_request_latency_seconds', 'Latency request ke model dalam detik',
    buckets=[0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0])
PREDICTION_CLASS = Counter('ml_prediction_class_total', 'Total prediksi per kelas', ['class_name'])

URL = "http://127.0.0.1:5002/invocations"
HEADERS = {"Content-Type": "application/json"}
CLASS_NAMES = {0: 'not_survived', 1: 'survived'}

# Data Titanic: Pclass, Sex, Age, SibSp, Parch, Fare, Embarked
SAMPLES = [
    [3, 1, 22.0, 1, 0, 7.25, 2],
    [1, 0, 38.0, 1, 0, 71.2833, 0],
    [2, 0, 26.0, 0, 0, 13.0, 2],
    [3, 0, 35.0, 1, 0, 53.1, 2],
    [1, 1, 54.0, 0, 0, 51.8625, 2],
]

def send_request():
    sample = random.choice(SAMPLES)
    payload = {
        "dataframe_split": {
            "columns": ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"],
            "data": [sample]
        }
    }

    REQUEST_COUNT.inc()
    start = time.time()

    try:
        response = requests.post(URL, headers=HEADERS, data=json.dumps(payload), timeout=5)
        latency = time.time() - start
        REQUEST_LATENCY.observe(latency)

        if response.status_code == 200:
            SUCCESS_COUNT.inc()
            result = response.json()
            pred = result.get('predictions', [0])[0]
            class_name = CLASS_NAMES.get(int(pred), 'unknown')
            PREDICTION_CLASS.labels(class_name=class_name).inc()
            print(f"  ✅ Prediksi: {class_name} | Latency: {latency:.3f}s")
        else:
            FAILURE_COUNT.inc()
            print(f"  ❌ Error status: {response.status_code}")

    except Exception as e:
        latency = time.time() - start
        REQUEST_LATENCY.observe(latency)
        FAILURE_COUNT.inc()
        print(f"  ❌ Exception: {e}")

if __name__ == "__main__":
    print("="*50)
    print("  PROMETHEUS EXPORTER - TITANIC MODEL")
    print("="*50)
    print("Metrics tersedia di: http://localhost:8000/metrics")
    print("Tekan Ctrl+C untuk berhenti\n")

    start_http_server(8000)

    while True:
        send_request()
        time.sleep(2)
