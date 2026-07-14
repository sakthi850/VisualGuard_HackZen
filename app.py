import cv2
from ultralytics import YOLO
from datetime import datetime
import os

# ==========================
# VisionGuard AI
# ==========================

# Load YOLO model
model = YOLO("yolov8n.pt")

# Video Path
VIDEO_PATH = "assets/crowd.mp4"

# Check video
if not os.path.exists(VIDEO_PATH):
    print(f"Video not found: {VIDEO_PATH}")
    exit()

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Unable to open video.")
    exit()

# Create screenshots folder
os.makedirs("screenshots", exist_ok=True)

# ==========================
# Variables
# ==========================

fire = False
saved = False
events = []
emergency_count = 0

MAX_CAPACITY = 20

FONT = cv2.FONT_HERSHEY_SIMPLEX

# ==========================
# Main Loop
# ==========================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, verbose=False)

    annotated = frame.copy()

    person_count = 0

    # ==========================
    # Detect ONLY People
    # ==========================

    for r in results:

        for box in r.boxes:

            cls = int(box.cls[0])

            if model.names[cls] != "person":
                continue

            person_count += 1

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            confidence = float(box.conf[0])

            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                (0,255,0),
                2
            )

            cv2.putText(
                annotated,
                "Person",
                (x1, y1-10),
                FONT,
                0.6,
                (0,255,0),
                2
            )

    # ==========================
    # Crowd Analysis
    # ==========================

    if person_count >= 10:

        crowd = "HIGH"

        crowd_color = (0,0,255)

    elif person_count >= 5:

        crowd = "MEDIUM"

        crowd_color = (0,255,255)

    else:

        crowd = "LOW"

        crowd_color = (0,255,0)

    risk = crowd

    occupancy = min(
        int((person_count / MAX_CAPACITY) * 100),
        100
    )

    emergency = fire or crowd == "HIGH"

    # ==========================
    # Keyboard Controls
    # ==========================

    key = cv2.waitKey(25) & 0xFF

    if key == ord("f"):

        fire = True

        events.append("Fire Detected")

    elif key == ord("r"):

        fire = False

        saved = False

        events.append("System Reset")

    elif key == ord("q"):

        break

    # ==========================
    # Save Screenshot Once
    # ==========================

    if emergency and not saved:

        filename = datetime.now().strftime(
            "screenshots/emergency_%H%M%S.jpg"
        )

        cv2.imwrite(filename, annotated)

        emergency_count += 1

        saved = True

        events.append("Emergency Screenshot Saved")

    # ==========================
    # Dashboard Background
    # ==========================

    overlay = annotated.copy()

    cv2.rectangle(
        overlay,
        (0,0),
        (420,480),
        (35,35,35),
        -1
    )

    cv2.addWeighted(
        overlay,
        0.72,
        annotated,
        0.28,
        0,
        annotated
    )
        # ==========================
    # Dashboard Title
    # ==========================

    cv2.putText(
        annotated,
        "VisionGuard AI",
        (15,35),
        FONT,
        1,
        (255,255,255),
        2
    )

    current_time = datetime.now().strftime("%d-%m-%Y %H:%M:%S")

    cv2.putText(
        annotated,
        current_time,
        (15,60),
        FONT,
        0.5,
        (220,220,220),
        1
    )

    # ==========================
    # Dashboard Information
    # ==========================

    cv2.putText(
        annotated,
        f"People Count : {person_count}",
        (15,100),
        FONT,
        0.75,
        (255,255,255),
        2
    )

    cv2.putText(
        annotated,
        f"Crowd Level : {crowd}",
        (15,135),
        FONT,
        0.75,
        crowd_color,
        2
    )

    cv2.putText(
        annotated,
        f"Risk Level : {risk}",
        (15,170),
        FONT,
        0.75,
        crowd_color,
        2
    )

    cv2.putText(
        annotated,
        f"Occupancy : {occupancy} %",
        (15,205),
        FONT,
        0.75,
        (255,255,255),
        2
    )

    fire_text = "YES" if fire else "NO"

    fire_color = (0,0,255) if fire else (0,255,0)

    cv2.putText(
        annotated,
        f"Fire : {fire_text}",
        (15,240),
        FONT,
        0.75,
        fire_color,
        2
    )

    cv2.putText(
        annotated,
        f"Emergencies : {emergency_count}",
        (15,275),
        FONT,
        0.75,
        (255,255,255),
        2
    )

    # ==========================
    # Emergency Panel
    # ==========================

    if emergency:

        cv2.putText(
            annotated,
            "EMERGENCY",
            (15,315),
            FONT,
            0.9,
            (0,0,255),
            3
        )

        cv2.putText(
            annotated,
            "EVACUATE IMMEDIATELY",
            (15,350),
            FONT,
            0.75,
            (0,0,255),
            2
        )

        cv2.arrowedLine(
            annotated,
            (80,430),
            (360,430),
            (0,255,0),
            8
        )

        cv2.putText(
            annotated,
            "EXIT",
            (370,440),
            FONT,
            1,
            (0,255,0),
            3
        )
            # ==========================
    # Recent Events
    # ==========================

    cv2.putText(
        annotated,
        "Recent Events",
        (15,390),
        FONT,
        0.65,
        (255,255,0),
        2
    )

    y = 420

    if len(events) == 0:

        cv2.putText(
            annotated,
            "System Monitoring...",
            (15,y),
            FONT,
            0.55,
            (255,255,255),
            2
        )

    else:

        for event in events[-3:]:

            cv2.putText(
                annotated,
                "- " + event,
                (15,y),
                FONT,
                0.55,
                (255,255,255),
                2
            )

            y += 25

    # ==========================
    # Footer Controls
    # ==========================

    cv2.rectangle(
        annotated,
        (0, annotated.shape[0]-35),
        (annotated.shape[1], annotated.shape[0]),
        (25,25,25),
        -1
    )

    cv2.putText(
        annotated,
        "Controls : F = Fire   |   R = Reset   |   Q = Quit",
        (15, annotated.shape[0]-10),
        FONT,
        0.6,
        (255,255,255),
        2
    )

    # ==========================
    # Display Window
    # ==========================

    cv2.imshow(
        "VisionGuard AI - Disaster & Emergency Exit Assistant",
        annotated
    )
        # ==========================
    # Loop Video
    # ==========================

    # If the video ends, restart it automatically
    if cap.get(cv2.CAP_PROP_POS_FRAMES) >= cap.get(cv2.CAP_PROP_FRAME_COUNT) - 1:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

# ==========================
# Cleanup
# ==========================

cap.release()
cv2.destroyAllWindows()