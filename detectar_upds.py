import cv2
import numpy as np
import tensorflow as tf

IMG_SIZE = 224

model = tf.keras.models.load_model("modelo_upds_mobilenet.h5")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("No se pudo abrir la camara")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        break

    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img, verbose=0)[0][0]

    if pred > 0.5:
        texto = "LOGO UPDS DETECTADO"
        color = (0, 255, 0)
    else:
        texto = "NO ES LOGO UPDS"
        color = (0, 0, 255)

    cv2.putText(frame, texto, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.imshow("Detector UPDS MobileNet", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()