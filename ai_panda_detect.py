import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import serial
import time

# 🔌 Connect to Arduino (CHANGE COM PORT)
arduino = serial.Serial("COM9", 9600)
time.sleep(2)  # Wait for Arduino reset

# Load model
model = load_model("keras_model.h5", compile=False)

# Load labels
class_names = open("labels.txt", "r").readlines()

# Open camera
cap = cv2.VideoCapture(0)

print("Camera opened:", cap.isOpened())

pump_state = 0  # 0 = OFF, 1 = ON

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    image = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
    image = np.asarray(image, dtype=np.float32).reshape(1, 224, 224, 3)
    image = (image / 127.5) - 1

    prediction = model.predict(image)
    index = np.argmax(prediction)
    class_name = class_names[index].strip()
    confidence_score = prediction[0][index]

    text = f"{class_name} ({round(confidence_score * 100, 2)}%)"
    cv2.putText(frame, text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)

    cv2.imshow("Panda Detector", frame)

    # 🐼 If panda detected
    if "PANDA" in class_name.upper() and confidence_score > 0.75:
        if pump_state == 0:
            print("🐼 PANDA DETECTED - WATER ON")
            arduino.write(b'1')  # Pump ON
            pump_state = 1
    else:
        if pump_state == 1:
            print("No Panda - WATER OFF")
            arduino.write(b'0')  # Pump OFF
            pump_state = 0

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
arduino.close()