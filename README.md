# PITCH VISION — AI Player Tracking

Drop in match footage, get back annotated video with player trails, team colours, and tracking IDs.

## Stack
- **Detection**: YOLO11x-seg (Ultralytics)
- **Tracking**: ByteTrack via Supervision
- **Camera stabilisation**: ORB homography trail warping
- **Team clustering**: HSV K-means
- **Output**: FFmpeg pipe (full colour fidelity)

## Run Locally

```bash
pip install -r requirements.txt
python app.py
# Open http://localhost:5000
```

## Deploy Free on Railway (recommended)

1. Push this folder to a GitHub repo
2. Go to railway.app → New Project → Deploy from GitHub
3. Select your repo — Railway auto-detects the Procfile
4. Done. Free tier gives 500 hours/month

**Important**: Railway's free tier has no GPU. Processing will run on CPU (~2-5 min per 5s clip).
For GPU, upgrade to Railway's $5/month Hobby plan or use Render with a GPU instance.

## Deploy Free on Render

1. Push to GitHub
2. render.com → New Web Service → connect repo
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn app:app --bind 0.0.0.0:$PORT --timeout 600 --workers 1`
5. Free tier available (spins down after inactivity)

## Local M4 MacBook (fastest)

The app auto-detects Apple Silicon MPS and uses it for ~5-10x GPU speedup.
Just run `python app.py` locally and open http://localhost:5000
