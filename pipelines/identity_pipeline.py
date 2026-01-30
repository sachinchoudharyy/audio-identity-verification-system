from core.audio.extractor import extract_audio
from core.audio.denoiser import denoise_audio
from core.audio.normalizer import normalize_audio
from core.asr.whisper_engine import WhisperASR
from core.nlp.text_cleaner import clean_text
from core.nlp.ner import NEREngine
from core.nlp.identity_extractor import extract_identity_fields
from core.nlp.identity_matcher import IdentityMatcher
from core.audio.stress_pyaudio import analyze_stress
from core.audio.hesitation import analyze_hesitation


from core.scoring.trust_score import compute_trust_score
import soundfile as sf
import os


def run_identity_pipeline(video_path, expected_identity):
    output_audio = "data/processed/audio.wav"

    print("[1] Extracting audio...")
    extract_audio(video_path, output_audio)

    print("[2] Noise reduction + normalization...")
    y, sr = denoise_audio(output_audio)
    y = normalize_audio(y)
    os.makedirs("data/processed", exist_ok=True)
    sf.write(output_audio, y, sr)

    print("[3] Transcribing speech...")
    asr = WhisperASR(model_size="medium")
    transcript = asr.transcribe(output_audio)

    print("[4] Cleaning text...")
    clean = clean_text(transcript)

    print("[5] Performing NER...")
    ner = NEREngine()
    entities = ner.extract_entities(clean)

    print("[6] Extracting identity fields...")
    extracted_identity = extract_identity_fields(entities)

    print("[7] Semantic identity matching...")
    matcher = IdentityMatcher()
    semantic_score = matcher.match(extracted_identity, expected_identity)

    print("[8] Voice stress analysis...")
    stress_score = analyze_stress(output_audio)

    print("[9] Speech hesitation analysis...")
    hesitation_score = analyze_hesitation(output_audio, transcript)


    ner_score = 1.0 if extracted_identity["name"] else 0.5

    print("[9] Final trust scoring...")
    trust = compute_trust_score(
        semantic_score,
        stress_score,
        ner_score,
        hesitation_score
    )

    return {
        "transcript": transcript,
        "entities": entities,
        "extracted_identity": extracted_identity,
        "semantic_score": semantic_score,
        "stress_score": stress_score,
        "trust_score": trust,
        "hesitation_score": hesitation_score

    }


if __name__ == "__main__":
    expected_identity = {
        "name": "Sachin Choudhary",
        "location": "Jaipur",
        "dob": "15 July 2003"
    }

    result = run_identity_pipeline(
        "data/input/sample1.mp4",
        expected_identity
    )

    print("\n===== FINAL IDENTITY VERIFICATION REPORT =====\n")
    for k, v in result.items():
        print(f"{k}: {v}")
