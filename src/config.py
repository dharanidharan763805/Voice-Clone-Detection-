from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
CACHE_DIR = ROOT / "cache"
REPORT_DIR = ROOT / "reports"

SR = 16000              # all audio is resampled to 16 kHz mono
CHUNK_SEC = 3.0         # analysis window (models are trained on this length)
HOP_SEC = 1.0           # hop for timelines / live detection

N_MFCC = 40
N_LFCC = 20
N_MELS_IMG = 64         # 2D CNN input: 64 mel bands
IMG_FRAMES = 188        # 3 s @ hop 256 -> 188 frames

WAV2VEC_NAME = "facebook/wav2vec2-base"

# Label convention everywhere: 0 = real (bona fide), 1 = fake (spoof / deepfake)
LABELS = {0: "real", 1: "fake"}
