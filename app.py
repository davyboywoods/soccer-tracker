import os
import uuid
import threading
import subprocess
from collections import deque, defaultdict
from flask import Flask, request, jsonify, send_file, render_template

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO
from sklearn.cluster import KMeans

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max upload

UPLOAD_DIR = "uploads"
OUTPUT_DIR = "outputs"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Job state store: job_id -> { status, progress, message, output_path }
jobs = {}
jobs_lock = threading.Lock()

# ── CONFIG ────────────────────────────────────────────────────────────────────
CONF_THRESHOLD = 0.35
NMS_THRESHOLD  = 0.45
SMOOTHER_LEN   = 8
LOST_BUFFER    = 120
MAX_TRAIL_LEN  = 20
SMOOTH_WINDOW  = 2
RANSAC_THRESH  = 1.0
N_TEAMS        = 2
CLUSTER_EVERY  = 8

# ── FFMPEG WRITER ─────────────────────────────────────────────────────────────
class FFmpegWriter:
    def __init__(self, path, width, height, fps):
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{width}x{height}",
            "-pix_fmt", "bgr24",
            "-r", str(fps),
            "-i", "pipe:0",
            "-vcodec", "libx264",
            "-crf", "18",
            "-preset", "fast",
            "-pix_fmt", "yuv420p",
            "-colorspace", "bt709",
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            "-color_range", "pc",
            path,
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def write(self, frame):
        self._proc.stdin.write(frame.tobytes())

    def close(self):
        self._proc.stdin.close()
        self._proc.wait()

    def __enter__(self):    return self
    def __exit__(self, *_): self.close()

# ── ORB HOMOGRAPHY ────────────────────────────────────────────────────────────
orb = cv2.ORB_create(nfeatures=500)
bf  = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

def _valid_H(H):
    if H is None or H.shape != (3, 3): return False
    if not np.all(np.isfinite(H)):     return False
    det = H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]
    return 1e-8 < abs(det) < 1e8

def get_homography(prev_gray, curr_gray):
    kp1, des1 = orb.detectAndCompute(prev_gray, None)
    kp2, des2 = orb.detectAndCompute(curr_gray, None)
    if des1 is None or des2 is None: return np.eye(3)
    matches = sorted(bf.match(des1, des2), key=lambda x: x.distance)
    if len(matches) < 20: return np.eye(3)
    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, RANSAC_THRESH)
    return H if _valid_H(H) else np.eye(3)

def _warp_pt(pt, H):
    p = np.array([pt[0], pt[1], 1.0], dtype=np.float64)
    r = H @ p
    if not np.all(np.isfinite(r)) or abs(r[2]) < 1e-9: return pt
    wx, wy = r[0] / r[2], r[1] / r[2]
    if not (np.isfinite(wx) and np.isfinite(wy)): return pt
    return (int(wx), int(wy))

# ── BBOX SMOOTHER ─────────────────────────────────────────────────────────────
def smooth_detections(detections, smooth_history):
    if detections.tracker_id is None or len(detections) == 0: return detections
    smoothed_xyxy = detections.xyxy.copy()
    for i, tid in enumerate(detections.tracker_id):
        tid = int(tid)
        smooth_history[tid].append(detections.xyxy[i].copy())
        smoothed_xyxy[i] = np.mean(smooth_history[tid], axis=0)
    detections.xyxy = smoothed_xyxy
    return detections

# ── TEAM CLUSTERING ───────────────────────────────────────────────────────────
def _torso_embed(frame, xyxy):
    x1, y1, x2, y2 = map(int, xyxy)
    bh = y2 - y1
    cy1 = y1 + int(bh * 0.25); cy2 = y1 + int(bh * 0.65)
    cx1 = x1 + int((x2 - x1) * 0.20); cx2 = x2 - int((x2 - x1) * 0.20)
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0: return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0], None, [16], [0, 180])
    cv2.normalize(hist, hist)
    return hist.flatten()

# ── TRAIL DRAWING ─────────────────────────────────────────────────────────────
def draw_trails(scene, detections, history_dict, H, team_assignments):
    if detections.tracker_id is None: return scene
    fh, fw = scene.shape[:2]
    palette = sv.ColorPalette.DEFAULT
    for i in range(len(detections.tracker_id)):
        tid = int(detections.tracker_id[i])
        x1, y1, x2, y2 = detections.xyxy[i]
        curr_feet = (int((x1 + x2) / 2), int(y2))
        if tid not in history_dict:
            history_dict[tid] = deque(maxlen=MAX_TRAIL_LEN)
        warped = deque(maxlen=MAX_TRAIL_LEN)
        for pt in history_dict[tid]:
            wp = _warp_pt(pt, H)
            if 0 <= wp[0] < fw and 0 <= wp[1] < fh: warped.append(wp)
        warped.append(curr_feet)
        history_dict[tid] = warped
        pts = list(history_dict[tid])
        if len(pts) < 2: continue
        smoothed = []
        for j in range(len(pts)):
            win = pts[max(0, j - SMOOTH_WINDOW): j + 1]
            smoothed.append((int(sum(p[0] for p in win)/len(win)), int(sum(p[1] for p in win)/len(win))))
        team = team_assignments.get(tid)
        if team == 0:   base = (0, 200, 255)
        elif team == 1: base = (255, 100, 50)
        else:           base = palette.colors[tid % len(palette.colors)].as_bgr()
        n = len(smoothed)
        for k in range(n - 1):
            alpha = (k + 1) / n
            seg   = tuple(int(c * alpha) for c in base)
            thick = max(1, int(round(1 + alpha)))
            p1, p2 = smoothed[k], smoothed[k + 1]
            if 0 <= p1[0] < fw and 0 <= p1[1] < fh and 0 <= p2[0] < fw and 0 <= p2[1] < fh:
                cv2.line(scene, p1, p2, seg, thick, cv2.LINE_AA)
    return scene

# ── CORE PROCESSING ───────────────────────────────────────────────────────────
def run_pipeline(job_id, input_path, output_path):
    def update(status, progress, message):
        with jobs_lock:
            jobs[job_id].update({"status": status, "progress": progress, "message": message})

    try:
        update("processing", 0, "Loading model...")
        model = YOLO('yolo11x-seg.pt')

        video_info = sv.VideoInfo.from_video_path(input_path)
        cap = cv2.VideoCapture(input_path)
        cv2_fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        fps = cv2_fps if (cv2_fps and abs(cv2_fps - video_info.fps) > 1.0) else video_info.fps
        total = video_info.total_frames

        tracker = sv.ByteTrack(
            frame_rate=int(round(fps)),
            track_activation_threshold=0.45,
            lost_track_buffer=LOST_BUFFER,
            minimum_matching_threshold=0.8,
            minimum_consecutive_frames=1,
        )
        ellipse_ann = sv.EllipseAnnotator(thickness=1)
        label_ann   = sv.LabelAnnotator(text_scale=0.4, text_thickness=1)

        trail_history    = {}
        team_assignments = {}
        embed_buffer     = defaultdict(list)
        smooth_history   = defaultdict(lambda: deque(maxlen=SMOOTHER_LEN))
        frame_count      = 0
        prev_gray        = None

        frames_gen = sv.get_video_frames_generator(input_path)
        update("processing", 2, f"Processing {total} frames at {fps:.0f}fps...")

        with FFmpegWriter(output_path, video_info.width, video_info.height, fps) as writer:
            for frame in frames_gen:
                frame_count += 1
                progress = int((frame_count / total) * 95) + 2

                if frame_count % 15 == 0:
                    update("processing", progress, f"Frame {frame_count}/{total}")

                curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                H = get_homography(prev_gray, curr_gray) if prev_gray is not None else np.eye(3)

                # Try MPS first, fall back to CPU
                try:
                    import torch
                    device = "mps" if torch.backends.mps.is_available() else "cpu"
                except Exception:
                    device = "cpu"

                results    = model.predict(frame, conf=CONF_THRESHOLD, device=device, verbose=False)[0]
                detections = sv.Detections.from_ultralytics(results)
                detections = detections[detections.class_id == 0]
                detections = detections.with_nms(threshold=NMS_THRESHOLD)
                detections = tracker.update_with_detections(detections)
                detections = smooth_detections(detections, smooth_history)

                if frame_count % CLUSTER_EVERY == 0 and detections.tracker_id is not None:
                    for i, tid in enumerate(detections.tracker_id):
                        emb = _torso_embed(frame, detections.xyxy[i])
                        if emb is not None:
                            embed_buffer[tid].append(emb)
                            if len(embed_buffer[tid]) > 12: embed_buffer[tid].pop(0)
                    ids = list(embed_buffer.keys())
                    if len(ids) >= N_TEAMS:
                        X = np.array([np.mean(embed_buffer[t], axis=0) for t in ids])
                        try:
                            lbls = KMeans(n_clusters=N_TEAMS, n_init=10, random_state=42).fit_predict(X)
                            for t, l in zip(ids, lbls): team_assignments[t] = int(l)
                        except Exception: pass

                annotated = frame.copy()
                annotated = draw_trails(annotated, detections, trail_history, H, team_assignments)
                annotated = ellipse_ann.annotate(annotated, detections)
                if detections.tracker_id is not None:
                    labels = [f"#{tid}" for tid in detections.tracker_id]
                    annotated = label_ann.annotate(annotated, detections, labels=labels)

                writer.write(annotated)
                prev_gray = curr_gray.copy()

        update("done", 100, "Complete!")
        with jobs_lock:
            jobs[job_id]["output_path"] = output_path

    except Exception as e:
        update("error", 0, str(e))

# ── ROUTES ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    if "video" not in request.files:
        return jsonify({"error": "No file"}), 400
    f = request.files["video"]
    if not f.filename:
        return jsonify({"error": "Empty filename"}), 400

    job_id    = str(uuid.uuid4())[:8]
    ext       = os.path.splitext(f.filename)[1] or ".mp4"
    in_path   = os.path.join(UPLOAD_DIR, f"{job_id}_input{ext}")
    out_path  = os.path.join(OUTPUT_DIR, f"{job_id}_tracked.mp4")
    f.save(in_path)

    with jobs_lock:
        jobs[job_id] = {"status": "queued", "progress": 0, "message": "Queued", "output_path": None}

    t = threading.Thread(target=run_pipeline, args=(job_id, in_path, out_path), daemon=True)
    t.start()

    return jsonify({"job_id": job_id})

@app.route("/status/<job_id>")
def status(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(job)

@app.route("/download/<job_id>")
def download(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
    if not job or not job.get("output_path"):
        return jsonify({"error": "Not ready"}), 404
    return send_file(job["output_path"], mimetype="video/mp4",
                     as_attachment=True, download_name=f"tracked_{job_id}.mp4")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
