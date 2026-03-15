# 💳 German Credit Risk — Loan Default Prediction

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/CatBoost-Classifier-yellow?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white"/>
  <img src="https://img.shields.io/badge/Domain-FinTech%20%2F%20Credit%20Risk-green?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge"/>
</p>

> A production-ready credit risk classification pipeline that predicts whether a loan applicant is a **good** or **bad** credit risk — built with CatBoost, containerized with Docker, and served via a web application.

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Project Structure](#-project-structure)
- [Tech Stack](#-tech-stack)
- [Getting Started](#-getting-started)
- [Dataset](#-dataset)
- [Model](#-model)
- [Docker Deployment](#-docker-deployment)
- [Contact](#-contact)

---

## 🔍 Overview

Credit risk assessment is one of the most critical tasks in the financial industry. This project builds a binary classification model on the **German Credit Dataset** to determine whether a loan applicant poses a **good** or **bad** credit risk.

What makes this project production-oriented:
- **CatBoost** — handles categorical features natively with minimal preprocessing
- **Dockerized** — fully containerized for easy deployment anywhere
- **Web App** — real-time predictions through a browser interface

---

## 📁 Project Structure

```
german-credit-risk/
│
├── app/                        # Web application code
│   └── ...
│
├── catboost_info/              # CatBoost training logs & metadata
│
├── Dockerfile                  # Container definition
├── .dockerignore               # Files excluded from Docker build
├── .gitignore
└── LICENSE
```

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.8+ |
| ML Model | CatBoost Classifier |
| Containerization | Docker |
| Web App | FastAPI / Gradio / Streamlit |
| Data Processing | Pandas, NumPy, Scikit-learn |

---

## ⚡ Getting Started

### Option 1 — Run with Docker (Recommended)

```bash
# Clone the repository
git clone https://github.com/ilkeroguz/german-credit-risk.git
cd german-credit-risk

# Build the Docker image
docker build -t german-credit-risk .

# Run the container
docker run -p 8080:8080 german-credit-risk
```

Open `http://localhost:8080` in your browser.

### Option 2 — Run Locally

```bash
# Clone the repository
git clone https://github.com/ilkeroguz/german-credit-risk.git
cd german-credit-risk

# Install dependencies
pip install -r requirements.txt

# Launch the app
python app/main.py
```

---

## 📦 Dataset

The **German Credit Dataset** is a classic benchmark dataset in credit risk modeling, originally provided by Prof. Hans Hofmann (University of Hamburg).

Key features include:

| Feature | Description |
|---------|-------------|
| `duration` | Loan duration in months |
| `credit_amount` | Amount of credit requested |
| `installment_rate` | Installment rate as % of disposable income |
| `age` | Applicant's age |
| `purpose` | Purpose of the loan |
| `credit_history` | Past credit history |
| `housing` | Housing status (own / free / rent) |
| + 13 others | Additional financial & personal attributes |

**Target:** `1` = Good credit risk, `2` = Bad credit risk

---

## 🤖 Model

**CatBoost Classifier** was chosen for this project because:

- Handles **categorical features natively** — no manual encoding required
- Robust to **overfitting** on small/medium datasets
- Strong out-of-the-box performance with minimal tuning
- Fast training even on CPU

CatBoost training metadata and logs are stored in the `catboost_info/` directory.

---

## 🐳 Docker Deployment

This project is fully containerized, making it easy to deploy on any cloud provider (AWS, GCP, Azure) or run locally without environment setup.

```bash
# Build
docker build -t german-credit-risk .

# Run
docker run -p 8080:8080 german-credit-risk

# Or use docker-compose if available
docker-compose up
```

---

## 📬 Contact

**İlker Oğuz** — AI & Data Developer

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/ilkeroguz/)
[![GitHub](https://img.shields.io/badge/GitHub-100000?style=flat-square&logo=github&logoColor=white)](https://github.com/ilkeroguz)
[![Email](https://img.shields.io/badge/Email-D14836?style=flat-square&logo=gmail&logoColor=white)](mailto:ilkeroguz.dev@gmail.com)

---

<p align="center">
  <i>Built with Python · CatBoost · Docker</i>
</p>
