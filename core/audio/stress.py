import librosa
import numpy as np

def analyze_stress(audio_path):
    y, sr = librosa.load(audio_path, sr=16000)

    pitch, _ = librosa.piptrack(y=y, sr=sr)
    pitch_std = np.std(pitch[pitch > 0])

    rms = librosa.feature.rms(y=y).mean()

    stress_score = (pitch_std + rms) / 2
    return float(stress_score)
