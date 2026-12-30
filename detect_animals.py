import cv2
import numpy as np
from ultralytics import YOLO
from tensorflow.keras.models import load_model
import os
import winsound
import threading
import time

# Load YOLO model
yolo_model = YOLO("yolov8n.pt")

# Load CNN model
model = load_model("animal_detection_model.h5")

# Animal classes (must match training order)
classes = [
"bear","brown bear","bull","camel","cattle","cheetah","chicken",
"deer","elephant","fox","giraffe","goat","horse","leopard",
"lion","monkey","pig","rabbit","raccoon","sheep","tiger","zebra"
]

# YOLO animal IDs (COCO dataset)
animal_ids = [14,15,16,17,18,19,20,21,22,23]

# ---------------------------------------------------
# Buzzer Alert Function
# ---------------------------------------------------
def trigger_buzzer(risk_level):
    """Triggers buzz alert sound for risky (High) & medium risky animals."""
    def _buzz():
        try:
            if risk_level == "High":
                for _ in range(3):
                    winsound.Beep(900, 180)
                    time.sleep(0.08)
                    winsound.Beep(1200, 180)
                    time.sleep(0.08)
            elif risk_level == "Medium":
                for _ in range(2):
                    winsound.Beep(750, 250)
                    time.sleep(0.1)
        except Exception as e:
            print("Buzzer alert error:", e)

    threading.Thread(target=_buzz, daemon=True).start()


# ---------------------------------------------------
# Classify cropped animal
# ---------------------------------------------------
def classify_animal(crop):

    crop = cv2.resize(crop,(224,224))
    crop = cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)
    crop = crop/255.0

    crop = np.expand_dims(crop,axis=0)

    pred = model.predict(crop,verbose=0)[0]

    class_id = int(np.argmax(pred))
    confidence = float(pred[class_id])

    cheetah_idx = classes.index("cheetah") if "cheetah" in classes else -1
    leopard_idx = classes.index("leopard") if "leopard" in classes else -1

    if cheetah_idx != -1 and pred[cheetah_idx] >= 0.28:
        if class_id == cheetah_idx or (class_id == leopard_idx and pred[cheetah_idx] >= pred[leopard_idx] - 0.25):
            return "cheetah"

    if confidence < 0.30 or class_id >= len(classes):
        return "unknown"
    else:
        return classes[class_id]


# ---------------------------------------------------
# Detect animals in frame
# ---------------------------------------------------
def detect_frame(frame):

    results = yolo_model(frame, conf=0.35)

    animal_count = {}

    for r in results:

        if r.boxes is None:
            continue

        for box in r.boxes:

            cls = int(box.cls[0])

            # Ignore non-animal objects
            if cls not in animal_ids:
                continue

            x1,y1,x2,y2 = map(int, box.xyxy[0])

            crop = frame[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            label = classify_animal(crop)

            animal_count[label] = animal_count.get(label, 0) + 1

            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,255),2)

            cv2.putText(
                frame,
                label,
                (x1,y1-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,0,255),
                2
            )

    return frame, animal_count


# ---------------------------------------------------
# Image Detection
# ---------------------------------------------------
def detect_image(path):

    img = cv2.imread(path)

    if img is None:
        print("Image could not be read")
        return

    img, animal_count = detect_frame(img)

    total = sum(animal_count.values())
    print(f"Detected Animals: {animal_count} (Total: {total})")

    # Risk assessment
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

    print(f"Risk Level: {risk}")

    # Trigger buzz alert for risky (High) & medium risky (Medium) animals
    if risk in ["High", "Medium"]:
        print(f"🚨 BUZZ ALERT ACTIVATED for {risk} Risk Intrusion!")
        trigger_buzzer(risk)

    cv2.imshow("Animal Detection",img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ---------------------------------------------------
# Auto detect file type
# ---------------------------------------------------
def detect(path):

    image_ext = [".jpg",".jpeg",".png",".bmp"]

    ext = os.path.splitext(path)[1].lower()

    if ext in image_ext:
        detect_image(path)
    else:
        print("Unsupported file format. Please provide an image file (.jpg, .jpeg, .png, .bmp).")


# ---------------------------------------------------
# Run detection
# ---------------------------------------------------
detect("test.jpg")