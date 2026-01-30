from core.audio.extractor import extract_audio
from core.audio.denoiser import denoise_audio
from core.audio.normalizer import normalize_audio
from core.asr.whisper_engine import WhisperASR
import soundfile as sf
import os


def run_pipeline(video_path):
    output_audio = "data/processed/audio.wav"

    print("[1] Extracting audio...")
    extract_audio(video_path, output_audio)

    print("[2] Noise reduction...")
    y, sr = denoise_audio(output_audio)

    print("[3] Normalizing audio...")
    y = normalize_audio(y)

    os.makedirs("data/processed", exist_ok=True)
    sf.write(output_audio, y, sr)

    print("[4] Transcribing speech using Whisper...")
    asr = WhisperASR(model_size="medium")
    text = asr.transcribe(output_audio)

    return text


if __name__ == "__main__":
    video_path = "data/input/sample.mp4"

    transcript = run_pipeline(video_path)

    print("\n===== TRANSCRIPTION OUTPUT =====\n")
    print(transcript)
