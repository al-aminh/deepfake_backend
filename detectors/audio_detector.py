import librosa
import numpy as np

class AudioDeepfakeDetector:
    def __init__(self):
        # Thresholds chosen empirically (can be tuned)
        self.fake_threshold = 0.75
        self.real_threshold = 0.25

    def extract_features(self, audio_path):
        y, sr = librosa.load(audio_path, sr=16000)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        mfcc_mean = np.mean(mfcc, axis=1)
        return mfcc_mean

    def predict(self, audio_path):
        features = self.extract_features(audio_path)

        # Simple heuristic-based scoring (baseline)
        variance = np.var(features)

        # Normalize variance into probability-like score
        fake_prob = min(max(variance / 1000, 0), 1)

        if fake_prob >= self.fake_threshold:
            verdict = "Likely AI-generated Audio"
        elif fake_prob <= self.real_threshold:
            verdict = "Likely Human Voice"
        else:
            verdict = "Uncertain / Mixed"

        return {
            "fake_probability": round(fake_prob, 4),
            "verdict": verdict
        }