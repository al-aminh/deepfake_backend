import cv2
import os
import uuid
from detectors.ffpp_face_image_detector import ImageDeepfakeDetector

class VideoDeepfakeDetector:
    def __init__(self):
        self.image_detector = ImageDeepfakeDetector()

    def extract_frames(self, video_path, frame_interval=30):
        cap = cv2.VideoCapture(video_path)
        frames = []
        count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if count % frame_interval == 0:
                frames.append(frame)

            count += 1

        cap.release()
        return frames

    def predict(self, video_path):
        frames = self.extract_frames(video_path)

        if len(frames) == 0:
            raise ValueError("No frames extracted from video")

        fake_scores = []

        for frame in frames[:20]:  # limit frames for performance
            result = self.image_detector.predict_frame(frame)
            fake_scores.append(result["fake_probability"])

        avg_fake = sum(fake_scores) / len(fake_scores)

        if avg_fake >= 0.75:
            verdict = "Likely Deepfake Video"
        elif avg_fake <= 0.25:
            verdict = "Likely Real Video"
        else:
            verdict = "Uncertain / Mixed"

        return {
            "fake_probability": round(avg_fake, 4),
            "verdict": verdict,
            "frames_analyzed": len(fake_scores)
        }
