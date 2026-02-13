"""
Dashboard with Digital Twin (Three.js) + Live Face Detection Stream.
Left: 3D digital twin. Right: camera stream with face detection (square boxes).
"""
import os
import cv2
import threading
import time
from flask import Flask, Response, send_from_directory, jsonify

app = Flask(__name__, static_folder="static")

current_frame = None
frame_lock = threading.Lock()
last_face_count = 0
last_face_positions = []  # list of {"nx": 0..1, "ny": 0..1} (stream coords → floor mapping)
detection_lock = threading.Lock()

# OpenCV Haar cascade for face detection (built-in)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def _run_face_detection(frame):
    """Run face detection; return list of (x, y, side) for square boxes. Stricter to reduce false positives."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    img_h, img_w = frame.shape[:2]
    area_img = img_w * img_h

    # Stricter params: higher minNeighbors = fewer false positives, larger minSize = ignore tiny noise
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.08,
        minNeighbors=10,
        minSize=(55, 55),
        maxSize=(int(img_w * 0.6), int(img_h * 0.6)),  # reject huge boxes (not a single face)
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    out = []
    for (x, y, w, h) in faces:
        # Reject if aspect ratio is not face-like (roughly 0.6 to 1.4)
        if w <= 0 or h <= 0:
            continue
        aspect = w / h
        if aspect < 0.55 or aspect > 1.8:
            continue
        # Reject too small (likely noise) or too large (whole scene)
        area = w * h
        if area < 0.008 * area_img or area > 0.4 * area_img:
            continue
        # Make a square: side = max(w, h), centered on face
        side = max(w, h)
        cx = x + w // 2
        cy = y + h // 2
        x1 = cx - side // 2
        y1 = cy - side // 2
        x1 = max(0, min(x1, img_w - side))
        y1 = max(0, min(y1, img_h - side))
        out.append((x1, y1, side))
    return out


def run_detection():
    """Capture from webcam and run face detection in a loop."""
    global current_frame, last_face_count, last_face_positions
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("No camera found. Connect a webcam and restart.")
        while True:
            with frame_lock:
                current_frame = _placeholder_frame()
            time.sleep(0.1)
        return

    print("Camera opened. Face detection running...")
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        squares = _run_face_detection(frame)
        for (x, y, side) in squares:
            x2, y2 = x + side, y + side
            # Nice square box: white border + green inner line
            cv2.rectangle(frame, (x, y), (x2, y2), (255, 255, 255), 3)
            cv2.rectangle(frame, (x + 2, y + 2), (x2 - 2, y2 - 2), (0, 255, 100), 2)
            label = "Face"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            label_y = max(y - 8, th + 4)
            cv2.rectangle(
                frame, (x, label_y - th - 4), (x + tw + 8, label_y + 2), (0, 255, 100), -1
            )
            cv2.putText(
                frame, label, (x + 4, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
            )
        with frame_lock:
            current_frame = frame
        with detection_lock:
            last_face_count = len(squares)
            img_h, img_w = frame.shape[:2]
            last_face_positions = []
            for (x, y, side) in squares:
                cx = x + side // 2
                cy = y + side // 2
                nx = cx / img_w if img_w else 0.5
                ny = cy / img_h if img_h else 0.5
                last_face_positions.append({"nx": round(nx, 4), "ny": round(ny, 4)})
    cap.release()


def _placeholder_frame():
    """Return a placeholder image when no camera is available."""
    import numpy as np
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[:] = (40, 40, 40)
    cv2.putText(
        img, "No camera found", (180, 220),
        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2
    )
    cv2.putText(
        img, "Connect a webcam and restart", (120, 260),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2
    )
    return img


def generate_frames():
    """MJPEG stream generator."""
    global current_frame
    while True:
        with frame_lock:
            if current_frame is None:
                time.sleep(0.05)
                continue
            frame = current_frame.copy()
        _, jpg = cv2.imencode(".jpg", frame)
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
        )
        time.sleep(0.03)


@app.route("/")
def index():
    return send_from_directory("static", "dashboard.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/detection")
def api_detection():
    """Return face count and normalized positions (nx, ny in 0..1) for stream→floor mapping."""
    with detection_lock:
        return jsonify({"faces": last_face_count, "positions": last_face_positions})


# Serve male.glb — look in project root first, then in static/
_glb_dir = None


def _find_male_glb():
    global _glb_dir
    if _glb_dir is not None:
        return _glb_dir
    root = os.path.dirname(os.path.abspath(__file__))
    if os.path.isfile(os.path.join(root, "male.glb")):
        _glb_dir = root
        return root
    static_path = os.path.join(root, "static", "male.glb")
    if os.path.isfile(static_path):
        _glb_dir = os.path.join(root, "static")
        return _glb_dir
    return None


@app.route("/model/male.glb")
def serve_glb():
    glb_dir = _find_male_glb()
    if glb_dir is None:
        return "male.glb not found. Put male.glb in the project folder or in static/", 404
    return send_from_directory(
        glb_dir,
        "male.glb",
        mimetype="model/gltf-binary",
        as_attachment=False,
    )


if __name__ == "__main__":
    glb_path = _find_male_glb()
    if glb_path:
        print("male.glb found at:", os.path.join(glb_path, "male.glb"))
    else:
        print("WARNING: male.glb not found. Put male.glb in the project folder or in static/")
    t = threading.Thread(target=run_detection, daemon=True)
    t.start()
    print("Open http://127.0.0.1:5000 in your browser")
    app.run(host="0.0.0.0", port=5000, threaded=True)
