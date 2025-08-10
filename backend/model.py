import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import sqlite3

MODEL_PATH = "model/medical_model.pkl"

def train_example_model(csv_path="data/medical_records.csv"):
    os.makedirs("model", exist_ok=True)
    df = pd.read_csv(csv_path)
    X = df[["age","blood_pressure","cholesterol","heart_rate","glucose"]]
    y = df["diagnosis"]
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X, y)
    joblib.dump(clf, MODEL_PATH)
    return MODEL_PATH

def predict_from_features(features):
    # load model if exists, otherwise train on sample data
    if not os.path.exists(MODEL_PATH):
        sample_csv = "data/medical_records.csv"
        if not os.path.exists(sample_csv):
            raise FileNotFoundError("No model and no sample data to train.")
        train_example_model(sample_csv)
    clf = joblib.load(MODEL_PATH)
    arr = np.array(features).reshape(1, -1)
    pred = clf.predict(arr)[0]
    return str(pred)

def init_db(db_path="data/patients.db"):
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS patients
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, age INTEGER, bp REAL, chol REAL, hr REAL, glu REAL, diagnosis TEXT)""")
    conn.commit()
    conn.close()
