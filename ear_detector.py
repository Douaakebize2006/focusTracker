import numpy as np
import cv2

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

CALIBRATION_SECONDS = 3
THRESHOLD_RATIO = 0.75
FALLBACK_THRESHOLD = 0.20

EMA_ALPHA = 0.3


def _euclidean(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))


def calculate_ear(landmarks, eye_indices, frame_w, frame_h):
    pts = [
        (landmarks[i].x * frame_w, landmarks[i].y * frame_h)
        for i in eye_indices
    ]

    P1, P2, P3, P4, P5, P6 = pts

    vertical_1 = _euclidean(P2, P6)
    vertical_2 = _euclidean(P3, P5)
    horizontal = max(_euclidean(P1, P4), 1e-6)

    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def get_average_ear(landmarks, frame_w, frame_h):
    left = calculate_ear(landmarks, LEFT_EYE, frame_w, frame_h)
    right = calculate_ear(landmarks, RIGHT_EYE, frame_w, frame_h)
    return (left + right) / 2.0


def ema_smooth(new_value, prev_smoothed):
    return EMA_ALPHA * new_value + (1 - EMA_ALPHA) * prev_smoothed


class EARCalibrator:
    def __init__(self):
        self._samples = []
        self.is_done = False
        self.threshold = FALLBACK_THRESHOLD
        self._start_time = None

    def add_sample(self, ear):
        import time

        if self._start_time is None:
            self._start_time = time.time()

        self._samples.append(ear)

        elapsed = time.time() - self._start_time

        if elapsed >= CALIBRATION_SECONDS:
            self._finalise()

    def _finalise(self):
        if len(self._samples) >= 10:
            baseline = float(np.mean(self._samples))
            self.threshold = round(baseline * THRESHOLD_RATIO, 4)
        else:
            self.threshold = FALLBACK_THRESHOLD

        self.is_done = True

    def seconds_remaining(self):
        import time

        if self._start_time is None:
            return CALIBRATION_SECONDS

        remaining = CALIBRATION_SECONDS - (time.time() - self._start_time)
        return max(0.0, remaining)


def draw_eye_landmarks(frame, landmarks, frame_w, frame_h):
    for idx in LEFT_EYE:
        x = int(landmarks[idx].x * frame_w)
        y = int(landmarks[idx].y * frame_h)
        cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

    for idx in RIGHT_EYE:
        x = int(landmarks[idx].x * frame_w)
        y = int(landmarks[idx].y * frame_h)
        cv2.circle(frame, (x, y), 2, (255, 180, 0), -1)
