import cv2
import numpy as np
from ultralytics import YOLO

# --- 1. YOUR CUSTOM COLOR SCHEME ---
RED = (0, 0, 255)       # Potholes
PURPLE = (200, 0, 200)  # Persons
BLUE = (255, 0, 0)      # Vehicles

# --- 2. THE BLINDSPOT OBJECTIVE (Road Zone) ---
ROAD_ZONE = np.array([[0, 480], [150, 250], [490, 250], [640, 480]], np.int32)

print("Loading Dual-AI Brains...")
model_objects = YOLO("yolov8n.pt") 
model_potholes = YOLO("https://huggingface.co/peterhdd/pothole-detection-yolov8/resolve/main/best.pt")

cap = cv2.VideoCapture(0)
print("ADAS System Online! Press 'q' to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    
    frame = cv2.resize(frame, (640, 480))
    
    # Draw the Blindspot Zone (Faint Green)
    overlay = frame.copy()
    cv2.fillPoly(overlay, [ROAD_ZONE], (0, 255, 0))
    cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

    res_obj = model_objects(frame, conf=0.45, verbose=False)
    res_pot = model_potholes(frame, conf=0.40, verbose=False)

    # --- THE MASTER ALERT FLAG ---
    blindspot_alert = False 

    # --- 1. CHECK PERSONS & VEHICLES ---
    for r in res_obj:
        for box in r.boxes:
            cls = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # Calculate where the object is touching the ground
            bottom_center = (int((x1 + x2) / 2), y2)
            
            # Did they step into the Blindspot?
            if cv2.pointPolygonTest(ROAD_ZONE, bottom_center, False) >= 0:
                blindspot_alert = True
            
            # Draw the Purple/Blue boxes regardless of where they are
            if cls == 0:
                cv2.rectangle(frame, (x1, y1), (x2, y2), PURPLE, 2)
                cv2.putText(frame, "PERSON", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, PURPLE, 2)
            elif cls in [2, 3, 5, 7]:
                cv2.rectangle(frame, (x1, y1), (x2, y2), BLUE, 2)
                cv2.putText(frame, "VEHICLE", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, BLUE, 2)

    # --- 2. CHECK POTHOLES ---
    for r in res_pot:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            bottom_center = (int((x1 + x2) / 2), y2)
            
            # Only track potholes IF they are in the driving path
            if cv2.pointPolygonTest(ROAD_ZONE, bottom_center, False) >= 0:
                blindspot_alert = True
                cv2.rectangle(frame, (x1, y1), (x2, y2), RED, 3)
                cv2.putText(frame, "POTHOLE", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2)

    # --- 3. TRIGGER THE VISUAL (AND AUDIO) ALERT ---
    if blindspot_alert:
        # Draw a massive Red Banner at the top of the screen
        cv2.rectangle(frame, (0, 0), (640, 50), (0, 0, 255), -1) 
        cv2.putText(frame, "WARNING: OBSTRUCTION IN BLINDSPOT!", (50, 35), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)
        
        # RASPBERRY PI HARDWARE NOTE:
        # This is exactly where you will tell the GPIO pin to turn on the Buzzer!
        # Example: GPIO.output(BUZZER_PIN, GPIO.HIGH)
        # print("BEEP BEEP BEEP!") 

    cv2.imshow("Commercial ADAS Matrix", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()