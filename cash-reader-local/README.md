# Cash Reader (local, no Docker)

Setup (Python 3.9 - 3.11 recommended):
    python -m venv venv
    venv\Scripts\activate          (Windows)   |   source venv/bin/activate   (Mac/Linux)
    pip install -r requirements.txt

Run:
    python app.py

Open http://localhost:8000   (API docs: http://localhost:8000/docs)

First scan downloads the OCR models (needs internet once), so it is slow the first time.
Scan history is stored in ./data (SQLite + cropped images).
Camera works on localhost. For phone use HTTPS (e.g. cloudflared tunnel) or use "Choose Bill Photo".
