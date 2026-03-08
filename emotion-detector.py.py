import cv2
import numpy as np
import os
import time
import urllib.request

EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

EMOTION_COLORS = {
    "Happy":    (0, 255, 128),
    "Sad":      (255, 100, 100),
    "Angry":    (0, 0, 255),
    "Fear":     (180, 0, 255),
    "Surprise": (0, 200, 255),
    "Disgust":  (0, 180, 60),
    "Neutral":  (200, 200, 200)
}

def draw_bar(frame, x, y, label, value, color, bar_width=130):
    filled = int(bar_width * value)
    cv2.rectangle(frame, (x, y), (x + bar_width, y + 10), (50, 50, 50), -1)
    cv2.rectangle(frame, (x, y), (x + max(filled, 0), y + 10), color, -1)
    cv2.putText(frame, f"{label[:7]}: {int(value*100)}%", (x, y - 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (210, 210, 210), 1)

def main():
    print("="*52)
    print("  LIVE EMOTION DETECTOR")
    print("  OpenCV Face Detection")
    print("="*52)

    emotion_net = None
    try:
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
        from keras.models import load_model as keras_load
        model_path = "emotion_model.hdf5"
        if not os.path.exists(model_path):
            print("  Downloading emotion model (~3MB)...")
            url = "https://github.com/oarriaga/face_classification/raw/master/trained_models/emotion_models/fer2013_mini_XCEPTION.102-0.66.hdf5"
            urllib.request.urlretrieve(url, model_path)
        emotion_net = keras_load(model_path, compile=False)
        print("  Emotion model loaded!")
    except Exception as e:
        print(f"  Face detection only mode (no emotion model: {e})")

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("  ERROR: Could not open webcam!")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("  Webcam ready! Press Q to quit.\n")

    prev_time = time.time()
    emotion_scores = {e: 0.0 for e in EMOTIONS}
    dominant = "Neutral"

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (210, h), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
        cv2.putText(frame, "EMOTION DETECTOR", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (100, 220, 255), 2)
        cv2.line(frame, (8, 36), (200, 36), (70, 70, 70), 1)

        if len(faces) > 0:
            for (fx, fy, fw, fh) in faces:
                color = EMOTION_COLORS.get(dominant, (200, 200, 200))
                if emotion_net is not None:
                    try:
                        face_roi = frame[fy:fy+fh, fx:fx+fw]
                        face_gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                        face_resized = cv2.resize(face_gray, (64, 64)).astype("float32") / 255.0
                        face_input = np.expand_dims(np.expand_dims(face_resized, -1), 0)
                        preds = emotion_net.predict(face_input, verbose=0)[0]
                        emotion_scores = {EMOTIONS[i]: float(preds[i]) for i in range(len(EMOTIONS))}
                        dominant = max(emotion_scores, key=emotion_scores.get)
                        color = EMOTION_COLORS.get(dominant, (200, 200, 200))
                    except Exception:
                        pass

                cv2.rectangle(frame, (fx, fy), (fx+fw, fy+fh), color, 2)
                conf_pct = int(emotion_scores.get(dominant, 0) * 100)
                label = f"{dominant.upper()} {conf_pct}%"
                lw = len(label) * 10
                cv2.rectangle(frame, (fx, fy-28), (fx+lw, fy), color, -1)
                cv2.putText(frame, label, (fx+4, fy-8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 2)

            y_pos = 52
            for emotion in EMOTIONS:
                score = emotion_scores.get(emotion, 0.0)
                c = EMOTION_COLORS.get(emotion, (180,180,180))
                draw_bar(frame, 8, y_pos, emotion, score, c)
                y_pos += 28
        else:
            cv2.putText(frame, "No face detected", (8, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140,140,140), 1)

        curr_time = time.time()
        fps = 1 / (curr_time - prev_time + 0.001)
        prev_time = curr_time
        cv2.putText(frame, f"FPS:{int(fps)}", (w-70, h-12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (130,130,130), 1)
        cv2.putText(frame, "Q=quit", (w-60, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (130,130,130), 1)

        cv2.imshow("Live Emotion Detector", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Bye!")

if __name__ == "__main__":
    main()
