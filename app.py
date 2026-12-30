from flask import Flask, render_template, request, redirect, url_for
import os
import cv2
import numpy as np
from ultralytics import YOLO
from tensorflow.keras.models import load_model
import sqlite3
import winsound
import threading
import time
from datetime import datetime

app = Flask(__name__)

# -------------------------------
# DATABASE SETUP
# -------------------------------
conn = sqlite3.connect("users.db", check_same_thread=False)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS users(
id INTEGER PRIMARY KEY AUTOINCREMENT,
username TEXT,
email TEXT,
password TEXT
)
""")

cursor.execute("""
CREATE TABLE IF NOT EXISTS detection_history(
id INTEGER PRIMARY KEY AUTOINCREMENT,
filename TEXT,
timestamp TEXT,
total_animals INTEGER,
detected_animals TEXT,
risk_level TEXT,
alert_triggered INTEGER,
image_path TEXT
)
""")

conn.commit()

# Seed sample history if empty
cursor.execute("SELECT COUNT(*) FROM detection_history")
if cursor.fetchone()[0] == 0:
    sample_records = [
        ("farm_perimeter_cam1.jpg", "2026-10-07 14:22:15", 1, "tiger (1)", "High", 1, "result.jpg"),
        ("crop_field_north.jpg", "2026-10-07 14:05:40", 2, "deer (2)", "Medium", 1, "result.jpg"),
        ("orchard_west_gate.jpg", "2026-10-07 13:48:10", 3, "monkey (3)", "Medium", 1, "result.jpg"),
        ("barn_entrance.jpg", "2026-10-07 12:30:22", 1, "rabbit (1)", "Low", 0, "result.jpg"),
        ("pasture_fence_east.jpg", "2026-10-07 11:15:05", 2, "bear (1), brown bear (1)", "High", 1, "result.jpg")
    ]
    cursor.executemany("""
    INSERT INTO detection_history (filename, timestamp, total_animals, detected_animals, risk_level, alert_triggered, image_path)
    VALUES (?, ?, ?, ?, ?, ?, ?)
    """, sample_records)
    conn.commit()

# -------------------------------
# FOLDERS
# -------------------------------
UPLOAD_FOLDER = "uploads"
STATIC_FOLDER = "static"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)
os.makedirs(os.path.join(STATIC_FOLDER, "history"), exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# -------------------------------
# LOAD MODELS
# -------------------------------
yolo_model = YOLO("yolov8n.pt")
cnn_model = load_model("animal_detection_model.h5")

# -------------------------------
# ANIMAL CLASSES (MATCH TRAINING)
# -------------------------------
classes = [
"bear","brown bear","bull","camel","cattle","cheetah",
"chicken","deer","elephant","fox","giraffe","goat",
"horse","leopard","lion","monkey","pig","rabbit",
"raccoon","sheep","tiger","zebra"
]

# -------------------------------
# YOLO ANIMAL IDS (COCO)
# -------------------------------
animal_yolo_ids = [14,15,16,17,18,19,20,21,22,23]

# -------------------------------
# BUZZ ALERT FUNCTION
# -------------------------------
def trigger_buzzer(risk_level):
    """Triggers an audible buzz alert on the machine for risky and medium risky animals."""
    def _buzz():
        try:
            if risk_level == "High":
                # High risk: 3 urgent alternating buzzer pulses
                for _ in range(3):
                    winsound.Beep(900, 180)
                    time.sleep(0.08)
                    winsound.Beep(1200, 180)
                    time.sleep(0.08)
            elif risk_level == "Medium":
                # Medium risk: 2 warning buzzer pulses
                for _ in range(2):
                    winsound.Beep(750, 250)
                    time.sleep(0.1)
        except Exception as e:
            print("Buzzer alert error:", e)

    threading.Thread(target=_buzz, daemon=True).start()

# -------------------------------
# HOME
# -------------------------------
@app.route("/")
def index():
    return render_template("index.html")

# -------------------------------
# LOGIN
# -------------------------------
@app.route("/login", methods=["GET","POST"])
def login():

    if request.method == "POST":

        email = request.form["email"]
        password = request.form["password"]

        cursor.execute(
            "SELECT * FROM users WHERE email=? AND password=?",
            (email,password)
        )

        user = cursor.fetchone()

        if user:
            return redirect(url_for("dashboard"))
        else:
            return render_template("login.html", error=True)

    return render_template("login.html")

# -------------------------------
# REGISTER
# -------------------------------
@app.route("/register", methods=["GET","POST"])
def register():

    if request.method == "POST":

        username = request.form["username"]
        email = request.form["email"]
        password = request.form["password"]

        cursor.execute(
            "INSERT INTO users (username,email,password) VALUES (?,?,?)",
            (username,email,password)
        )

        conn.commit()

        return render_template("register.html", success=True)

    return render_template("register.html")

# -------------------------------
# DASHBOARD
# -------------------------------
@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")

# -------------------------------
# DETECTION FUNCTION
# -------------------------------
def detect_animals(img):

    results = yolo_model(img)

    animal_count = {}

    cheetah_idx = classes.index("cheetah") if "cheetah" in classes else -1
    leopard_idx = classes.index("leopard") if "leopard" in classes else -1

    for r in results:

        if r.boxes is None:
            continue

        for box in r.boxes:

            cls = int(box.cls[0])
            conf = float(box.conf[0])

            # ignore non-animals
            if cls not in animal_yolo_ids:
                continue

            if conf < 0.35:
                continue

            x1,y1,x2,y2 = map(int, box.xyxy[0])

            crop = img[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            crop = cv2.resize(crop,(224,224))
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crop = crop / 255.0
            crop = np.expand_dims(crop, axis=0)

            pred = cnn_model.predict(crop, verbose=0)[0]

            class_id = int(np.argmax(pred))
            confidence = float(pred[class_id])

            # Cheetah & Leopard disambiguation (spotted big cat resolution)
            if cheetah_idx != -1 and pred[cheetah_idx] >= 0.28:
                if class_id == cheetah_idx or (class_id == leopard_idx and pred[cheetah_idx] >= pred[leopard_idx] - 0.25):
                    animal = "cheetah"
                    confidence = float(pred[cheetah_idx])
                else:
                    animal = classes[class_id]
            elif confidence < 0.30:
                animal = "unknown"
            else:
                animal = classes[class_id]

            animal_count[animal] = animal_count.get(animal, 0) + 1

            # draw bounding box
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)

            label = f"{animal} {confidence:.2f}"

            cv2.putText(
                img,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

    # Fallback: If no boxes found by YOLO, analyze full image with CNN
    if len(animal_count) == 0:
        h, w = img.shape[:2]
        full_crop = cv2.resize(img, (224, 224))
        full_crop = cv2.cvtColor(full_crop, cv2.COLOR_BGR2RGB) / 255.0
        pred_full = cnn_model.predict(np.expand_dims(full_crop, axis=0), verbose=0)[0]
        top_id = int(np.argmax(pred_full))
        conf_full = float(pred_full[top_id])

        if cheetah_idx != -1 and pred_full[cheetah_idx] >= 0.28:
            animal = "cheetah"
            conf_full = float(pred_full[cheetah_idx])
        elif conf_full >= 0.30:
            animal = classes[top_id]
        else:
            animal = "unknown"

        if animal != "unknown" or conf_full >= 0.20:
            animal_count[animal] = 1
            cv2.rectangle(img, (10, 10), (w - 10, h - 10), (0, 0, 255), 2)
            cv2.putText(
                img,
                f"{animal} {conf_full:.2f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2
            )

    return img, animal_count

# -------------------------------
# UPLOAD IMAGE
# -------------------------------
@app.route("/upload", methods=["POST"])
def upload():

    if "file" not in request.files:
        return "No file uploaded"

    file = request.files["file"]

    if file.filename == "":
        return "No selected file"

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    img = cv2.imread(filepath)

    if img is None:
        return "Image could not be read"

    img, animal_count = detect_animals(img)

    total = sum(animal_count.values())

    # -------------------------------
    # RISK CALCULATION & BUZZ ALERT
    # -------------------------------
    high_risk_animals = [
        "tiger","lion","bear","brown bear","leopard",
        "cheetah","elephant"
    ]
    medium_risk_animals = [
        "bull","cattle","pig","monkey","deer","fox","camel","raccoon","zebra"
    ]

    cleaned_detected = [a.lower().strip() for a in animal_count.keys()]
    has_high = any(a in [h.lower().strip() for h in high_risk_animals] for a in cleaned_detected)
    has_medium = any(a in [m.lower().strip() for m in medium_risk_animals] for a in cleaned_detected)

    if has_high:
        risk = "High"
    elif has_medium:
        risk = "Medium"
    elif "unknown" in cleaned_detected:
        risk = "Medium"
    elif total > 5:
        risk = "High"
    elif total > 2:
        risk = "Medium"
    elif total > 0:
        risk = "Low"
    else:
        risk = "Safe"

    # Trigger buzz alert for risky (High) & medium risky (Medium) animals
    is_alert = risk in ["High", "Medium"]
    if is_alert:
        trigger_buzzer(risk)

    result_img = "result.jpg"
    result_path = os.path.join(STATIC_FOLDER, result_img)
    cv2.imwrite(result_path, img)

    # Save timestamped history image
    history_filename = f"hist_{int(time.time())}_{file.filename}"
    history_folder = os.path.join(STATIC_FOLDER, "history")
    os.makedirs(history_folder, exist_ok=True)
    cv2.imwrite(os.path.join(history_folder, history_filename), img)

    # Record in detection_history table
    detected_str = ", ".join([f"{k} ({v})" for k, v in animal_count.items()]) if animal_count else "None detected"
    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute("""
        INSERT INTO detection_history (filename, timestamp, total_animals, detected_animals, risk_level, alert_triggered, image_path)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (file.filename, timestamp_str, total, detected_str, risk, 1 if is_alert else 0, f"history/{history_filename}"))
    conn.commit()

    return render_template(
        "result.html",
        animals=animal_count,
        total=total,
        risk=risk,
        alert=is_alert,
        image=result_img
    )

# -------------------------------
# PERFORMANCE ANALYSIS
# -------------------------------
@app.route("/performance")
def performance():
    cursor.execute("SELECT * FROM detection_history ORDER BY id DESC LIMIT 5")
    recent_history = cursor.fetchall()
    return render_template("performance.html", recent_history=recent_history)

# -------------------------------
# HISTORY MODULE
# -------------------------------
@app.route("/history")
def history():
    cursor.execute("SELECT * FROM detection_history ORDER BY id DESC")
    records = cursor.fetchall()
    return render_template("history.html", history=records)

# -------------------------------
# DELETE HISTORY RECORD
# -------------------------------
@app.route("/delete_history/<int:record_id>", methods=["POST"])
def delete_history(record_id):
    cursor.execute("DELETE FROM detection_history WHERE id=?", (record_id,))
    conn.commit()
    return redirect(url_for("history"))

# -------------------------------
# CLEAR ALL HISTORY
# -------------------------------
@app.route("/clear_history", methods=["POST"])
def clear_history():
    cursor.execute("DELETE FROM detection_history")
    conn.commit()
    return redirect(url_for("history"))


# -------------------------------
# RUN APP
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True)