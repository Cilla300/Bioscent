import cv2
import numpy as np

# Open camera (use the one that worked)
cap = cv2.VideoCapture(0, cv2.CAP_MSMF)

print("Camera opened:", cap.isOpened())

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # ---- BLACK COLOR RANGE ----
    lower_black = np.array([0, 0, 0])
    upper_black = np.array([180, 255, 60])
    mask_black = cv2.inRange(hsv, lower_black, upper_black)

    # ---- WHITE COLOR RANGE ----
    lower_white = np.array([0, 0, 200])
    upper_white = np.array([180, 40, 255])
    mask_white = cv2.inRange(hsv, lower_white, upper_white)

    combined_mask = mask_black + mask_white

    contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detected = False

    for cnt in contours:
        area = cv2.contourArea(cnt)

        if area > 80:   # adjust if needed
            detected = True
            x, y, w, h = cv2.boundingRect(cnt)

            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 3)
            cv2.putText(frame, "PANDA DETECTED", (x,y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0,255,0), 2)

    cv2.imshow("Live Detection", frame)

    # 🚨 IF PANDA DETECTED → PRINT + STOP
    if detected:
        print("🐼 PANDA DETECTED!")
        print(">>> SPRAY ACTIVATED <<<")
        break

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()