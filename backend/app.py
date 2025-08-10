from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import sqlite3
import os
from backend.model import predict_from_features, init_db

app = FastAPI(title="AI Medical Diagnosis Platform")
DB_PATH = "data/patients.db"

@app.on_event("startup")
def startup():
    os.makedirs("data", exist_ok=True)
    init_db(DB_PATH)

class Patient(BaseModel):
    name: str
    age: int
    blood_pressure: float
    cholesterol: float
    heart_rate: float
    glucose: float

@app.post("/diagnose")
def diagnose(patient: Patient):
    features = [patient.age, patient.blood_pressure, patient.cholesterol, patient.heart_rate, patient.glucose]
    pred = predict_from_features(features)
    # save to sqlite
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS patients
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, age INTEGER, bp REAL, chol REAL, hr REAL, glu REAL, diagnosis TEXT)""")
    c.execute("INSERT INTO patients (name, age, bp, chol, hr, glu, diagnosis) VALUES (?, ?, ?, ?, ?, ?, ?)",
              (patient.name, patient.age, patient.blood_pressure, patient.cholesterol, patient.heart_rate, patient.glucose, pred))
    conn.commit()
    conn.close()
    return {"diagnosis": pred}

@app.get("/history")
def history():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id, name, age, diagnosis FROM patients ORDER BY id DESC LIMIT 50")
    rows = c.fetchall()
    conn.close()
    return {"records": [{"id": r[0], "name": r[1], "age": r[2], "diagnosis": r[3]} for r in rows]}
