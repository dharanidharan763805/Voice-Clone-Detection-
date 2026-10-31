"""REST + WebSocket API.

  uvicorn api.main:app --host 0.0.0.0 --port 8000

POST /predict         multipart file upload -> JSON
WS   /ws/live         send binary float32 PCM (16 kHz mono); receive JSON every 3 s window
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool

from src import config as C
from src.detector import Detector
from src.features import load_audio

app = FastAPI(title="DeepFake Voice Detection API")
det = Detector()


@app.get("/health")
def health():
    return {"status": "ok", "models": det.available}


@app.post("/predict")
async def predict(file: UploadFile = File(...), threshold: float = 0.5):
    suffix = Path(file.filename or "a.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
    y = load_audio(tmp.name)
    r = await run_in_threadpool(det.predict_waveform, y, C.SR, C.CHUNK_SEC, None, threshold)
    return {
        "label": r["label"],
        "prob_fake": r["prob_fake"],
        "per_model": r["per_model"],
        "timeline": [{"start": s, "prob_fake": float(p)}
                     for s, p in zip(r["chunk_starts"], r["chunk_probs"])],
    }


@app.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    await ws.accept()
    buf = np.zeros(0, dtype=np.float32)
    n = int(C.CHUNK_SEC * C.SR)
    try:
        while True:
            data = await ws.receive_bytes()
            buf = np.concatenate([buf, np.frombuffer(data, dtype=np.float32)])
            if len(buf) >= n:
                chunk, buf = buf[:n], buf[n // 3:]     # keep ~2 s overlap
                if float(np.sqrt(np.mean(chunk ** 2))) < 0.003:
                    await ws.send_json({"label": "silence"})
                    continue
                r = await run_in_threadpool(det.predict_waveform, chunk, C.SR)
                await ws.send_json({"label": r["label"], "prob_fake": r["prob_fake"],
                                    "per_model": r["per_model"]})
    except WebSocketDisconnect:
        pass
