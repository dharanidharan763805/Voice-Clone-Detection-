"""Review queue: where uncertain / disputed customer clips wait for a TRUSTED reviewer.

Customers do not know whether a clip is real or fake (that is why they use the app), so their
answers are never used as training labels. Instead:

    scan is uncertain (or disputed)  ->  queue (clip + what the models said)
    reviewer (admin) listens         ->  verified label  (real | fake)
    src/auto_retrain.py              ->  trains on verified labels only, behind a safety gate

Layout (all inside <root>/review):
    clips/<id>.wav     the audio (16 kHz mono)
    queue.json         id -> metadata of clips waiting for a decision
    verified.json      id -> {label, by, ts}  (the trusted dataset)
"""
import json
import shutil
import time
from pathlib import Path

UNCERTAIN_LOW, UNCERTAIN_HIGH = 0.40, 0.60      # scans inside this band are worth a human look


def _read(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    tmp.replace(path)


class ReviewStore:
    def __init__(self, root):
        self.root = Path(root)
        self.clips = self.root / "clips"
        self.queue_path = self.root / "queue.json"
        self.verified_path = self.root / "verified.json"

    # ------------------------------------------------------------------ queue
    def worth_reviewing(self, p_fake, disputed=False):
        return bool(disputed or UNCERTAIN_LOW <= p_fake <= UNCERTAIN_HIGH)

    def add(self, clip_id, wav_path, filename, p_fake, per_model=None, reason="uncertain", claim=None):
        """Queue a clip. Returns False if it is already queued / already verified."""
        q, v = _read(self.queue_path), _read(self.verified_path)
        if clip_id in v:
            return False
        if clip_id in q:                        # keep the strongest reason
            if reason == "disputed":
                q[clip_id]["reason"] = "disputed"
            if claim:
                q[clip_id]["claim"] = claim
            _write(self.queue_path, q)
            return True
        if not Path(wav_path).exists():
            return False
        self.clips.mkdir(parents=True, exist_ok=True)
        shutil.copy(wav_path, self.clips / f"{clip_id}.wav")
        q[clip_id] = {"file": filename, "p_fake": round(float(p_fake), 3),
                      "per_model": {k: round(float(x), 3) for k, x in (per_model or {}).items()},
                      "reason": reason, "claim": claim, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
        _write(self.queue_path, q)
        return True

    def pending(self):
        """Queue sorted: disputed first, then closest to 50% (most informative to label)."""
        q = _read(self.queue_path)
        items = [dict(id=i, **m) for i, m in q.items() if not m.get("skipped")]
        items.sort(key=lambda m: (m.get("reason") != "disputed", abs(m["p_fake"] - 0.5)))
        return items

    def skip(self, clip_id):
        q = _read(self.queue_path)
        if clip_id in q:
            q[clip_id]["skipped"] = True
            _write(self.queue_path, q)

    def discard(self, clip_id):
        q = _read(self.queue_path)
        if q.pop(clip_id, None) is not None:
            _write(self.queue_path, q)
        (self.clips / f"{clip_id}.wav").unlink(missing_ok=True)

    # ------------------------------------------------------------------ trusted labels
    def label(self, clip_id, label, reviewer="admin"):
        assert label in ("real", "fake")
        q, v = _read(self.queue_path), _read(self.verified_path)
        meta = q.pop(clip_id, None) or v.get(clip_id, {})
        v[clip_id] = {"label": label, "by": reviewer, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                      "file": meta.get("file", ""), "p_fake": meta.get("p_fake")}
        _write(self.verified_path, v)
        _write(self.queue_path, q)

    def verified(self):
        """List of {'id','label','path','ts',...} that have an audio file, oldest first."""
        v = _read(self.verified_path)
        out = []
        for cid, m in v.items():
            p = self.clips / f"{cid}.wav"
            if p.exists():
                out.append(dict(id=cid, path=str(p), **m))
        out.sort(key=lambda m: m["ts"])
        return out

    def stats(self):
        q, v = _read(self.queue_path), _read(self.verified_path)
        return {"pending": sum(1 for m in q.values() if not m.get("skipped")),
                "skipped": sum(1 for m in q.values() if m.get("skipped")),
                "verified": len(v),
                "verified_real": sum(1 for m in v.values() if m["label"] == "real"),
                "verified_fake": sum(1 for m in v.values() if m["label"] == "fake")}
