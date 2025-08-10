Quickstart:
1. python -m venv .venv
2. pip install -r requirements.txt
3. python -c "from backend.model import train_example_model; train_example_model('data/medical_records.csv')"
4. uvicorn backend.app:app --reload
