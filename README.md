# AI-Based Multimodal Identity Verification System

## 🔹 Overview
A production-grade multimodal biometric identity verification system using:

- Audio processing
- Speech recognition (Whisper)
- NLP-based identity extraction (spaCy)
- Semantic verification (BERT)
- Voice stress & hesitation analysis
- Trust score fusion
- REST API using FastAPI

This system performs **secure identity verification from video input**, suitable for e-KYC, banking, fintech, and digital onboarding applications.

---

## 🔹 System Architecture

Video → Audio → ASR → NLP → Semantic Match → Stress → Hesitation → Trust Score


---


## 🔹 Tech Stack

- Python
- FFmpeg
- OpenAI Whisper
- spaCy Transformer
- Sentence Transformers (BERT)
- librosa
- pyAudioAnalysis
- FastAPI
- Postman

---


## 🔹 Features

- High-accuracy speech recognition
- Named Entity Recognition (NER)
- Semantic identity verification
- Voice stress detection
- Speech hesitation analysis
- REST API for real-time verification

---


## 🔹 API Usage

### Endpoint

POST /verify-identity


### Request (form-data)

- video → MP4 file
- expected_identity → JSON

Example:

```json
{
  "name": "Sachin Choudhary",
  "location": "Jaipur",
  "dob": "15 July 2003"
}
🔹 Sample Response
{
  "status": "success",
  "data": {
    "transcript": "...",
    "entities": [...],
    "semantic_score": 0.97,
    "stress_score": 0.18,
    "hesitation_score": 0.11,
    "trust_score": 94.6
  }
}
🔹 How to Run
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload
