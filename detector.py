import time
import yaml
import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict, deque
from alerts import send_telegram_image
from face_module import detect_faces_and_landmarks, is_eye_contact

with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

MODEL_PATH = cfg.get("model_path", "yolov8s.pt")
VIDEO_SRC = cfg.get("video_source", 0)
IMG_SZ = cfg.get("imgsz", 640)
MIN_CONF = cfg.get("min_conf", 0.35)
BORDER = cfg.get("border_line", [0, 300, 1280, 300])
TELEGRAM = cfg.get("telegram", {})
SPEED_THRESH = cfg.get("speed_threshold_px", 20)
LOITER_FRAMES = cfg.get("loiter_frames", 150)

model = YOLO(MODEL_PATH)
tracks = {}
next_track = 0

def find_closest_track(center, max_dist=50):
    best_id = None
    best_d = max_dist+1
    for tid, t in tracks.items():
        cx, cy = t['center']
        d = np.hypot(center[0]-cx, center[1]-cy)
        if d < best_d:
            best_d = d
            best_id = tid
    return best_id, best_d

def annotate_frame(frame, detections):
    for det in detections:
        x1,y1,x2,y2 = det['xyxy']
        cls = det['class_name']
        conf = det['conf']
        tid = det.get('track_id', None)
        label = f"{cls} {conf:.2f}"
        cv2.rectangle(frame, (x1,y1), (x2,y2), (255,200,0), 2)
        cv2.putText(frame, label, (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,200,0), 2)
        if tid is not None:
            cv2.putText(frame, f"ID:{tid}", (x1, y2+15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
    cv2.line(frame, (BORDER[0], BORDER[1]), (BORDER[2], BORDER[3]), (0,0,255), 2)
    return frame

def run():
    global next_track
    cap = cv2.VideoCapture(VIDEO_SRC)
    if not cap.isOpened():
        print("ERROR: cannot open video source", VIDEO_SRC)
        return

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

    print("Starting detection. Press ESC to exit.")
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        orig = frame.copy()
        frame_idx += 1

        results = model(frame, imgsz=IMG_SZ)[0]
        detections = []
        if results.boxes is not None:
            for box in results.boxes:
                x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                class_name = model.names[cls_id] if model.names else str(cls_id)
                if conf < MIN_CONF:
                    continue
                cx = int((x1+x2)/2)
                cy = int((y1+y2)/2)

                tid, dist = find_closest_track((cx,cy), max_dist=60)
                if tid is None:
                    tid = next_track
                    next_track += 1
                    tracks[tid] = {'center':(cx,cy), 'stationary_count':0, 'history': deque(maxlen=50)}
                else:
                    prev = tracks[tid]['center']
                    if np.hypot(prev[0]-cx, prev[1]-cy) < 2:
                        tracks[tid]['stationary_count'] += 1
                    else:
                        tracks[tid]['stationary_count'] = 0
                    tracks[tid]['center'] = (cx, cy)
                    tracks[tid]['history'].append((cx,cy))

                speed = 0
                hist = tracks[tid]['history']
                if len(hist) >= 2:
                    xold,yold = hist[-2]
                    speed = abs(cy - yold)

                border_crossed = False
                by = BORDER[1]
                if cy > by:
                    border_crossed = True

                detections.append({
                    'xyxy': (x1,y1,x2,y2),
                    'center': (cx,cy),
                    'class_name': class_name,
                    'conf': conf,
                    'track_id': tid,
                    'speed': speed,
                    'border_crossed': border_crossed,
                    'stationary_count': tracks[tid]['stationary_count']
                })

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = detect_faces_and_landmarks(rgb)
        for f in faces:
            top, right, bottom, left = f['loc']
            lm = f['landmarks']
            cx = int((left + right) / 2)
            cy = int((top + bottom) / 2)
            eye_contact = is_eye_contact(lm, frame_w)
            detections.append({
                'xyxy': (left, top, right, bottom),
                'center': (cx, cy),
                'class_name': "face",
                'conf': 1.0,
                'track_id': None,
                'speed': 0,
                'border_crossed': (cy > BORDER[1]),
                'eye_contact': eye_contact
            })

        reasons = []
        for d in detections:
            cls = d['class_name']
            if d.get('border_crossed', False):
                reasons.append(f"{cls} crossed border")
            if d.get('speed',0) >= SPEED_THRESH:
                reasons.append(f"{cls} moving fast")
            if d.get('stationary_count',0) >= LOITER_FRAMES:
                reasons.append(f"{cls} loitering")
            if cls == 'face' and d.get('eye_contact', False):
                reasons.append("face making eye contact")
            lowcls = cls.lower()
            if any(k in lowcls for k in ['gun','knife','weapon']):
                reasons.append("weapon detected")

        if TELEGRAM.get("enabled") and reasons:
            caption = f"Alert: {'; '.join(reasons)} (frame {frame_idx})"
            try:
                send_telegram_image(TELEGRAM['bot_token'], TELEGRAM['chat_id'], orig, caption=caption)
                print("Sent telegram alert:", caption)
            except Exception as e:
                print("Telegram alert failed:", e)

        annotated = annotate_frame(frame, detections)
        if reasons:
            cv2.putText(annotated, ", ".join(reasons)[:200], (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)

        cv2.imshow("Ashvdhama - Border Detection Module", annotated)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run()
