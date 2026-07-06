# Deployment Guide — Comment Toxicity Detection (Streamlit)

This guide covers everything needed to set up, run, and deploy the
Streamlit application, as required by the project's **Deployment
Guide** deliverable.

## 1. Prerequisites
- Python 3.10–3.12
- pip
- ~2 GB free disk space (TensorFlow + dependencies)
- The Jigsaw `train.csv` / `test.csv` files in `data/`

## 2. Local Setup

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd comment_toxicity_detection

# 2. Create an isolated virtual environment (portable across OSes)
python -m venv venv
source venv/bin/activate           # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the NLTK stopwords corpus (one-time)
python -c "import nltk; nltk.download('stopwords')"
```

## 3. Data Preparation
Place `train.csv` and `test.csv` inside `data/`. These are the
Kaggle Jigsaw Toxic Comment Classification Challenge files (id,
comment_text, and 6 binary label columns for train.csv; id and
comment_text for test.csv).

## 4. Generate EDA Assets (optional but recommended)
```bash
python src/eda.py
```
This populates `assets/` with the charts and summary statistics shown
in the Streamlit dashboard tab.

## 5. Train the Model
```bash
python src/train.py --epochs 3 --batch-size 256
```
- On a single CPU core this takes roughly 4–6 minutes for the full
  159,571-row dataset (~1.3M parameters, 3 epochs).
- For a fast local smoke test, use `--sample-size 5000 --epochs 1`.
- Artifacts are written to `models/`: `toxicity_model.keras`,
  `tokenizer.pickle`, `metrics.json`.

## 6. Run the App Locally
```bash
streamlit run app.py
```
Streamlit prints a local URL (default `http://localhost:8501`) and a
network URL for other devices on the same LAN.

## 7. Deploying to Streamlit Community Cloud
1. Push the repository to a **public GitHub repo** (mandatory per the
   project evaluation metrics).
2. Make sure `models/toxicity_model.keras`, `models/tokenizer.pickle`,
   and `models/metrics.json` are committed (or use [Git LFS](https://git-lfs.com/)
   if they exceed GitHub's file-size limits) — the app cannot make
   predictions without them.
3. Go to https://share.streamlit.io, sign in with GitHub, and click
   **"New app"**.
4. Select the repository, branch, and set the main file path to
   `app.py`.
5. Streamlit Cloud automatically installs `requirements.txt`. Add a
   `packages.txt` file only if a system-level dependency is required
   (not needed for this project).
6. Click **Deploy**. The first build takes a few minutes while
   TensorFlow installs.

## 8. Deploying with Docker (alternative)
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && python -c "import nltk; nltk.download('stopwords')"
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```
```bash
docker build -t comment-toxicity-app .
docker run -p 8501:8501 comment-toxicity-app
```

## 9. Troubleshooting
| Symptom | Fix |
|---|---|
| `No trained model found` error in the app | Run `python src/train.py` first. |
| `LookupError: Resource stopwords not found` | Run `python -c "import nltk; nltk.download('stopwords')"`. |
| Slow training on CPU-only machines | Use `--sample-size` to train on a subset, or reduce `--epochs`. |
| Out-of-memory during training | Lower `--batch-size` (e.g., 64 or 128). |

## 10. Post-Deployment Checklist (per project evaluation metrics)
- [ ] Code is modular (functional blocks across `src/` modules).
- [ ] Code follows PEP 8 (https://www.python.org/dev/peps/pep-0008/).
- [ ] Code is maintainable and portable (works cross-platform, no
      hard-coded absolute paths).
- [ ] GitHub repository is public with a proper `README.md`.
- [ ] `README.md` documents the workflow and execution steps.
- [ ] A demo video of the working Streamlit app is recorded and
      posted to LinkedIn.
