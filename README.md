Credit Card Fraud Detection API

Overview

This project implements an end-to-end Machine Learning system for credit card fraud detection using a Random Forest classifier. The trained model is deployed through a FastAPI REST service and containerized with Docker.

The project includes:

Data preprocessing
Model training and evaluation
Threshold tuning
Feature importance analysis
REST API deployment with FastAPI
Docker containerization
Model persistence using Joblib

Dataset

The project uses the Credit Card Fraud Detection dataset from Kaggle:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The dataset contains anonymized transaction features obtained through Principal Component Analysis (PCA).

Dataset characteristics:

284,807 transactions
Highly imbalanced dataset
Fraud rate ≈ 0.17%
30 input features plus target variable

Project Architecture

Dataset
→ Data Preprocessing
→ Random Forest Training
→ Model Evaluation
→ Joblib Model Serialization (.pkl)
→ FastAPI Deployment
→ Docker Containerization
→ REST API Inference

Installation

1. Clone repository

git clone https://github.com/your_username/fraud-detection-api.git
cd fraud-detection-api

2. Create virtual environment

python -m venv venv

3. Activate environment

Windows:

venv\Scripts\activate

Linux/Mac:

source venv/bin/activate

4. Install dependencies

pip install -r requirements.txt

Run FastAPI

python -m uvicorn main:app --reload

Open:

http://127.0.0.1:8000/docs

to access the Swagger UI.

Docker
Build image

docker build -t fraud-api .

Run container

docker run -p 8000:8000 fraud-api

Model Performance
Test Set Results (Threshold = 0.8)

Fraud Class:

Precision: 0.88
Recall: 0.70
F1-score: 0.78

Cross Validation

Mean F1-score: 0.80

The decision threshold was increased from 0.5 to 0.8 to reduce false positives and improve precision in fraud detection scenarios.

Feature Importance

Top 5 most important features identified by the Random Forest model:

| Feature | Importance |
|----------|------------|
| V14 | 18.4% |
| V10 | 11.4% |
| V12 | 10.1% |
| V4  | 9.8% |
| V17 | 9.7% |

Technologies Used

Python
Scikit-Learn
Pandas
NumPy
FastAPI
Uvicorn
Joblib
Docker
Git

Future Improvements

Hyperparameter optimization
Model monitoring
CI/CD pipeline
Cloud deployment (AWS, Azure or GCP)
Experiment tracking with MLflow
Advanced fraud detection models (XGBoost, LightGBM)

Author

Rodrigo Quezada

Civil Electrical Engineer specialized in Algorithms, Machine Learning and Deep Learning.