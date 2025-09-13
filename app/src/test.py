import json
import requests

data = {
  "Age": 22,
  "Sex": "female",
  "Job": 2,
  "Housing": "own",
  "Saving_accounts": "little",
  "Checking_account": "moderate",
  "Credit_amount": 5951,
  "Duration": 48,
  "Purpose": "radio/TV"
}

url = "http://localhost:8000/predict"

response = requests.post(url, json=data)

# Basit test kontrolü
assert response.status_code == 200
assert "prediction" in response.json()
print("✅ Test passed:", response.json())
