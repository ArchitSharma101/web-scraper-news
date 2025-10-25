DMA (News Analytics) — Railway deployment guide
===============================================

This repository contains a Flask-based news analytics pipeline. The app is prepared for deployment to Railway with a minimal set of deployment artifacts.

What's included for deployment
- `Procfile` — starts the app with gunicorn: `web: gunicorn app:app --bind 0.0.0.0:$PORT`
- `runtime.txt` — requests Python 3.11
- `requirements.txt` — pip dependencies (includes `gunicorn`)
- `.gitignore` — ignores local virtualenv, reports, data, exports, and other generated files

Pre-deploy checklist
1. Environment variables
   - Set `API_KEY` in Railway environment variables (do NOT commit secrets to source control).
     - In the project `Settings` on Railway, add `API_KEY` with your news API or scraping key.
2. Optional pins
   - `requirements.txt` currently lists top-level packages without pinned versions. For reproducible builds, pin versions (e.g., `pandas==2.2.0`). You can generate a pinned list from a working virtualenv:

```bash
pip freeze > requirements.txt
```

3. Large dependencies & build time
   - The requirements include many heavy libraries (spaCy, gensim, pyLDAvis, plotly). Railway will install these during build which may increase build time and memory use. Consider trimming unused packages for the deployed service if you don't need them in production.

4. Files excluded from the repo
   - `venv/`, `reports/`, `exports/`, `data/`, and `__pycache__/` are ignored and have been removed from the repository to reduce size.

How Railway runs the app
- Railway will use the `Procfile` command. Gunicorn will read the Flask `app` object from `app.py` (module: `app`, variable: `app`). No additional wsgi file is necessary.

Recommended runtime / resource notes
- If builds fail due to memory limits while installing packages, consider using a Railway plan with more build memory or deploying with a Docker image that pre-installs heavy binaries.

Local smoke test (optional)
1. Create a fresh virtualenv and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Start locally with gunicorn (binds to port 8000):

```bash
gunicorn app:app --bind 0.0.0.0:8000
```

3. Open http://127.0.0.1:8000 in a browser.

If you'd like I can:
- Initialize a git repository here and make an initial commit ready to push to a remote.
- Pin `requirements.txt` from the current environment.
- Run the local smoke test here (it will install packages and may take several minutes).
