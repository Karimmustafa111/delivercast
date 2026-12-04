# DeliverCast: run the project

1. Install:        pip install -r requirements.txt
2. Train models:   python train_models.py        (creates the .pkl files)
3. Start the API:  uvicorn app:app --reload
4. Open:           http://127.0.0.1:8000        (the UI)

API docs (auto-generated): http://127.0.0.1:8000/docs
Endpoint: POST /predict  -> eta (min), risk (%), parts (why), vehicles (what-if)
If the API is offline, the UI falls back to the built-in model math.
