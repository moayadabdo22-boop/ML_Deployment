# California Housing – End-to-End ML Prediction System

This project implements a full end-to-end Machine Learning deployment pipeline using the California Housing Dataset.  
The system includes data preprocessing, model training, API deployment, and a web-based user interface for predictions.

---

## 🔥 Main Features
- Automated preprocessing for housing CSV files
- Robust Random Forest regression model
- FastAPI backend with `/predict` endpoint
- Upload a CSV file and get predictions instantly
- Visualization of Actual vs Predicted values (Base64 image)
- Web-based frontend (HTML/JS) – no installation required

---

## 📁 Project Structure
ML-Deployment/
│
├── backend/
│ ├── app.py
│ ├── preprocess.py
│ ├── predict.py
│ ├── visualize.py
│
├── frontend/
│ ├── index.html
│
├── models/
│ ├── model.pkl
│
├── datasets/
│ ├── housing.csv
│
├── logs.txt
├── README.md
└── .gitignore

yaml
Copy code

---

## 🚀 Run Backend
Create virtual environment and start the API:
```bash
source venv/bin/activate
uvicorn backend.app:app --reload
API will run at:

cpp
Copy code
http://127.0.0.1:8000
Interactive docs:

arduino
Copy code
http://127.0.0.1:8000/docs
🌐 Run Frontend
Simply open:

bash
Copy code
frontend/index.html
Upload a CSV file → get:

First 50 predictions

Base64 prediction plot

🧠 Model Information
Algorithm: RandomForestRegressor

Stored in: models/model.pkl

Trained on California Housing Dataset

📌 Requirements
nginx
Copy code
fastapi
uvicorn
pandas
scikit-learn
matplotlib
joblib
📘 Author
Developed for academic and training purposes as part of Task 3 — End-to-End ML Deployment System.
