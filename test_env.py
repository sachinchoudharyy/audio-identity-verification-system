import whisper
import librosa
import spacy
from sentence_transformers import SentenceTransformer

print("Whisper:", whisper.__version__)
print("Librosa:", librosa.__version__)

nlp = spacy.load("en_core_web_trf")
model = SentenceTransformer("all-MiniLM-L6-v2")

print("All modules loaded successfully!")


# | Stage              | Technology                   | Purpose             |
# | ------------------ | ---------------------------- | ------------------- |
# | Video Processing   | FFmpeg                       | Audio extraction    |
# | Audio Cleaning     | librosa, noisereduce         | Noise removal       |
# | Speech Recognition | OpenAI Whisper               | ASR                 |
# | NLP Preprocessing  | regex                        | Text cleaning       |
# | Entity Recognition | spaCy Transformer            | Identity extraction |
# | Semantic Matching  | BERT (Sentence Transformers) | Identity validation |
# | Stress Detection   | librosa DSP                  | Voice liveness      |
# | Scoring Engine     | Python + NumPy               | Trust fusion        |
#   |
