import tensorflow as tf
import tensorflow_hub as hub
from tensorflow_docs.vis import embed
import numpy as np
import cv2

import time
from collections import deque

# Import matplotlib libraries
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
import matplotlib.patches as patches

# Some modules to display an animation using imageio.
import imageio
from IPython.display import HTML, display

model_name = "movenet_lightning"

MODEL_HANDLE = "https://tfhub.dev/google/movenet/singlepose/lightning/4"
movenet = hub.load(MODEL_HANDLE)

def run_movenet(frame_bgr):
    # Convert to RGB, resize to 192x192, int32 as required by MoveNet
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    input_img = tf.image.resize_with_pad(tf.expand_dims(img_rgb, axis=0), 192, 192)
    input_img = tf.cast(input_img, dtype=tf.int32)

    outputs = movenet(input_img)
    if "output_0" in outputs:
        kps = outputs["output_0"].numpy()[0, 0, :, :]  # shape (17, 3): y, x, score
    elif "outputs" in outputs:
        kps = outputs["outputs"].numpy()[0, 0, :, :]
    else:
        # Fallback: try first tensor
        kps = list(outputs.values())[0].numpy()[0, 0, :, :]

    # Convert normalized (y, x) to pixel coords
    keypoints = []
    for i in range(17):
        y, x, s = kps[i]
        keypoints.append((int(x * w), int(y * h), float(s)))
    return keypoints  # list of (x, y, score)

# Define the mapping of keypoints to body parts
keypoint_names = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder',
                  'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
                  'left_knee', 'right_knee', 'left_ankle', 'right_ankle']

# ========== Utility ==========
# MoveNet keypoint indices (for readability)
NOSE = 0
LEFT_EYE = 1; RIGHT_EYE = 2
LEFT_EAR = 3; RIGHT_EAR = 4
LEFT_SHOULDER = 5; RIGHT_SHOULDER = 6
LEFT_ELBOW = 7; RIGHT_ELBOW = 8
LEFT_WRIST = 9; RIGHT_WRIST = 10
LEFT_HIP = 11; RIGHT_HIP = 12
LEFT_KNEE = 13; RIGHT_KNEE = 14
LEFT_ANKLE = 15; RIGHT_ANKLE = 16

def angle(a, b, c):
    # Angle at point b (in degrees) between vectors ba and bc; points are (x,y,conf)
    ax, ay, _ = a; bx, by, _ = b; cx, cy, _ = c
    v1 = np.array([ax - bx, ay - by], dtype=np.float32)
    v2 = np.array([cx - bx, cy - by], dtype=np.float32)
    denom = (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    cosang = np.clip(np.dot(v1, v2) / denom, -1.0, 1.0)
    return np.degrees(np.arccos(cosang))

def conf_ok(p, thr=0.5):  # keypoint has enough confidence
    return p[2] >= thr

def is_slouching(kps):
    LS = kps[LEFT_SHOULDER]
    LH = kps[LEFT_HIP]
    LW = kps[LEFT_ELBOW]
    spine_angle = angle(LS, LH, LW)
    if not all(conf_ok(p) for p in [LS, LH, LW]):
        return False
    shoulders_y = LS[1]
    hips_y = LH[1]
    return (spine_angle < 100) and (shoulders_y > hips_y + 80)

def on_event(event_name):
    #placeholder event
    print(f"[ACTION] {event_name} at {time.strftime('%H:%M:%S')}")
# ========== Debounce / state machine ==========
class BooleanEdgeTrigger:
    """Fires once when a boolean condition transitions from False->True (rise) or True->False (fall)."""
    def __init__(self, min_frames_on=3, min_frames_off=3):
        self.history = deque(maxlen=max(min_frames_on, min_frames_off))
        self.state = False
        self.min_on = min_frames_on
        self.min_off = min_frames_off

    def update(self, value):
        self.history.append(value)
        if not self.state and sum(self.history) >= self.min_on and len(self.history) == self.history.maxlen:
            self.state = True
            return "rising"
        if self.state and sum(1 for v in self.history if not v) >= self.min_off and len(self.history) == self.history.maxlen:
            self.state = False
            return "falling"
        return None

    def main(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Could not open webcam.")
            return

        # One trigger per detector
        Slouch_trigger_detector = BooleanEdgeTrigger(min_frames_on=10, min_frames_off=10)

        fps_times = deque(maxlen=20)

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.time()

            kps = run_movenet(frame)

            # Visualize keypoints
            for (x, y, s) in kps:
                if s >= 0.5:
                    cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

            # Evaluate detectors
            rh = right_hand_raised(kps)
            sq = is_squat(kps)
            ac = arms_crossed(kps)

            # Edge triggers → actions
            if (edge := right_hand_trigger.update(rh)) == "rising":
                on_event("RIGHT_HAND_RAISED")
            if (edge := squat_trigger.update(sq)) == "rising":
                on_event("SQUAT_STARTED")
            if (edge := crossed_trigger.update(ac)) == "rising":
                on_event("ARMS_CROSSED")

            # FPS
            fps_times.append(time.time() - t0)
            fps = len(fps_times) / sum(fps_times) if fps_times else 0.0
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.imshow("Pose Actions (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    if __name__ == "__main__":
        # Quieter TensorFlow logs (optional)
        import os
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
        main()