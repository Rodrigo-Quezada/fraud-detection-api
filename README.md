Credit card fraud detection API

This project was developed during May 2026 and implements a Machine Learning pipeline for the previous task using
Random Forest and FastAPI deployment.

The system includes:
- Data preprocessing
- Model training and evaluation
- Threshold tuning
- Feature importance analysis
- REST API with FAST API
- Docker containerization

The architecture process was the following:
Dataset => Model Training => Random Forest => joblib (to obtain the .pkl file) => FastApi =>
Docker => REST API

Also, the project used the credit card fraud detection dataset from Kaggle in the following link:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud (placed at the root of the project)
The dataset contains anonymized transaction features  obtained through PCA (Principal Component Analysis)
transformation.

Installation
1. Clone repository:

git clone https://github.com/your_username/fraud-detection-api.git
cd fraud-detection-api

2. Create virtual environment

python -m venv venv

3. Activate environment

venv\Scripts\activate

4. Install dependencies

pip install -r requirements.txt

## Run FastAPI

python -m uvicorn main:app --reload

Open
http://127.0.0.1:8000/docs

##Docker

1. Build image:
docker build -t fraud-api .

2. Run container:
docker run -p 8000:8000 fraud-api