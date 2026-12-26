import os, random, time, urllib.request
import cv2
import numpy as np
import mediapipe as mp

MODEL = "hand_landmarker.task"
URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
if not os.path.exists(MODEL):
    urllib.request.urlretrieve(URL, MODEL)

vision = mp.tasks.vision
detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2))

def get_element(hand):
    wrist = hand[0]
    def dist(p):
        return (p.x - wrist.x) ** 2 + (p.y - wrist.y) ** 2
    up = sum(dist(hand[t]) > dist(hand[t - 2]) for t in (8, 12, 16, 20))
    return {4: "FIRE", 2: "WATER", 1: "AIR", 0: "EARTH"}.get(up)

def new_particle(x, y, element):
    r = random.uniform
    if element == "FIRE":
        vx, vy, color = r(-3, 3), r(-12, -4), (0, random.randint(50, 200), 255)
    elif element == "WATER":
        vx, vy, color = r(-4, 4), r(-6, 2), (255, random.randint(100, 200), 0)
    elif element == "AIR":
        vx, vy, color = r(-12, 12), r(-3, 3), (220, 220, 200)
    else:
        vx, vy, color = r(-4, 4), r(-4, 2), (30, random.randint(70, 120), 150)
    return [x, y, vx, vy, random.randint(12, 25), color, element]

cam = cv2.VideoCapture(0)
particles = []
start = time.time()

while cam.isOpened():
    ok, frame = cam.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect_for_video(image, int((time.time() - start) * 1000))

    for hand in result.hand_landmarks:
        element = get_element(hand)
        if element:
            x, y = int(hand[9].x * w), int(hand[9].y * h)
            particles += [new_particle(x, y, element) for _ in range(15)]
            cv2.putText(frame, element, (x - 50, y + 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

    layer = np.zeros_like(frame)
    for p in particles:
        p[0] += p[2]
        p[1] += p[3]
        p[4] -= 1
        if p[6] in ("WATER", "EARTH"):
            p[3] += 0.8  # gravity
        cv2.circle(layer, (int(p[0]), int(p[1])), max(2, p[4] // 2), p[5], -1)
    particles = [p for p in particles if p[4] > 0]

    frame = cv2.add(frame, cv2.GaussianBlur(layer, (15, 15), 0))
    cv2.imshow("Elements - press q to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()
detector.close()