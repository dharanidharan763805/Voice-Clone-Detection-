"""Self-learning from user feedback, with a trust check (no full retraining needed).

Every time you press "Actually REAL / FAKE" the app keeps the *features* of that clip's
3-second windows (hand-crafted features + wav2vec embeddings), the truth you gave and a
TRUST WEIGHT (0..1). On the next scan every window is compared with that memory:

    * a window very close to something you taught -> the memory's label gets a say,
      scaled by how much that teaching is trusted
    * a window that looks new                     -> the normal ensemble decides alone

Nobody (not even you) is always right, so teaching is not blindly accepted:
    * feedback the models agree with (or are unsure about)   -> full trust
    * feedback the models strongly disagree with              -> the app asks "are you sure?";
      the answer sets the trust (first-hand knowledge 0.8, "just a feeling" 0.25)
    * feedback that contradicts something you taught earlier  -> the app asks which one is right

The base models (rf, knn, w2v_lr, cnn) are never modified, so "Forget everything"
always returns to the original behaviour.
"""
import json
import time
from pathlib import Path

import numpy as np

# Cosine similarity (after the base model's own StandardScaler) at which memory starts to count.
SIM_START = {"w": 0.80, "h": 0.75}
SIM_SAME = 0.90      # "this is (almost) the same audio" - used to detect contradicting teaching
TOP_K = 5
TEMP = 0.05          # how sharply the closest memory windows dominate
MAX_INFLUENCE = 0.90  # memory can never fully overrule the models

# trust levels
W_FULL = 1.0         # models agree / unsure
W_MILD = 0.7         # models lean the other way, but not strongly
W_SURE = 0.8         # models strongly disagree, user says "I know it 100%"
W_UNSURE = 0.25      # models strongly disagree, user says "just a feeling"
DISPUTE_BELOW = 0.25  # models give the user's answer less than this probability -> "strong disagreement"


def _unit(a):
    a = np.nan_to_num(np.asarray(a, dtype=np.float32))
    n = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.maximum(n, 1e-8)


def support_for(truth, p_fake):
    """How much the models back the user's answer (0..1)."""
    return float(p_fake) if truth == "fake" else float(1.0 - p_fake)


def weight_for_support(support):
    if support >= 0.5:
        return W_FULL
    if support >= DISPUTE_BELOW:
        return W_MILD
    return None          # strong disagreement -> must ask the user


class FeedbackMemory:
    def __init__(self, path):
        self.path = Path(path)
        self.meta_path = self.path.with_suffix(".json")
        self._empty()
        self.meta = {}
        self.load()

    def _empty(self):
        self.Xh = np.zeros((0, 0), dtype=np.float32)
        self.Xw = np.zeros((0, 0), dtype=np.float32)
        self.y = np.zeros(0, dtype=np.int8)
        self.ids = np.zeros(0, dtype="U16")
        self.wt = np.zeros(0, dtype=np.float32)

    # ------------------------------------------------------------------ storage
    def load(self):
        if self.path.exists():
            try:
                with np.load(self.path, allow_pickle=False) as d:
                    self.Xh, self.Xw = d["Xh"], d["Xw"]
                    self.y, self.ids = d["y"], d["ids"]
                    self.wt = d["wt"] if "wt" in d.files else np.ones(len(self.y), dtype=np.float32)
            except Exception:       # corrupt file -> start clean instead of crashing the app
                self._empty()
        if self.meta_path.exists():
            try:
                self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            except Exception:
                self.meta = {}

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.stem + "_tmp.npz")
        np.savez(tmp, Xh=self.Xh, Xw=self.Xw, y=self.y, ids=self.ids, wt=self.wt)
        tmp.replace(self.path)
        self.meta_path.write_text(json.dumps(self.meta, indent=1), encoding="utf-8")

    def reset(self, delete_file=True):
        self._empty()
        self.meta = {}
        if delete_file:
            for f in (self.path, self.meta_path):
                if f.exists():
                    f.unlink()

    # ------------------------------------------------------------------ info
    @property
    def n_windows(self):
        return int(len(self.y))

    @property
    def n_clips(self):
        return int(len(set(self.ids.tolist())))

    def counts(self):
        clips_real = len({i for i, t in zip(self.ids, self.y) if t == 0})
        clips_fake = len({i for i, t in zip(self.ids, self.y) if t == 1})
        return clips_real, clips_fake

    def clips(self):
        """List of taught clips (newest first) for the 'what did I learn' table."""
        rows = []
        for cid in dict.fromkeys(self.ids.tolist()):
            m = self.meta.get(cid, {})
            rows.append({"id": cid, "file": m.get("filename", cid), "you_said": m.get("truth", "?"),
                         "models_said": m.get("base_p"), "trust": m.get("weight", 1.0),
                         "status": m.get("status", "accepted"), "when": m.get("ts", "")})
        return rows[::-1]

    # ------------------------------------------------------------------ learn
    def add(self, clip_id, truth, Xh, Xw=None, max_windows=60, weight=1.0, info=None):
        """truth: 'real' | 'fake'. Teaching the same clip again replaces its old label."""
        label = 1 if truth == "fake" else 0
        Xh = np.asarray(Xh, dtype=np.float32)
        if len(Xh) == 0:
            return 0
        idx = (np.linspace(0, len(Xh) - 1, max_windows).astype(int)
               if len(Xh) > max_windows else np.arange(len(Xh)))     # even spread over the clip
        Xh = Xh[idx]
        has_w = (Xw is not None and np.asarray(Xw).ndim == 2 and np.asarray(Xw).shape[1] > 0
                 and len(Xw) > idx.max())
        Xw = np.asarray(Xw, dtype=np.float32)[idx] if has_w else None

        if self.n_windows and self.Xh.shape[1] != Xh.shape[1]:      # feature layout changed -> old memory unusable
            self.reset(delete_file=False)
        if self.n_windows:                                          # same clip taught again -> replace it
            keep = self.ids != clip_id
            self.Xh, self.Xw, self.y = self.Xh[keep], self.Xw[keep], self.y[keep]
            self.ids, self.wt = self.ids[keep], self.wt[keep]
        n_old = self.n_windows
        if n_old == 0:
            self.Xh = np.zeros((0, Xh.shape[1]), dtype=np.float32)

        mw = self.Xw.shape[1] if n_old else 0
        if Xw is None:                                              # no embeddings for this clip
            Xw = np.full((len(Xh), mw), np.nan, dtype=np.float32)
        elif mw != Xw.shape[1]:                                     # first embeddings (or size changed)
            self.Xw = np.full((n_old, Xw.shape[1]), np.nan, dtype=np.float32)

        self.Xh = np.vstack([self.Xh, Xh])
        base = self.Xw if n_old else np.zeros((0, Xw.shape[1]), dtype=np.float32)
        self.Xw = np.vstack([base, Xw])
        self.y = np.concatenate([self.y, np.full(len(Xh), label, dtype=np.int8)])
        self.ids = np.concatenate([self.ids, np.full(len(Xh), clip_id, dtype="U16")])
        self.wt = np.concatenate([self.wt, np.full(len(Xh), float(weight), dtype=np.float32)])
        m = dict(info or {})
        m.update(truth=truth, weight=round(float(weight), 2), ts=time.strftime("%Y-%m-%d %H:%M"),
                 windows=int(len(Xh)))
        m.setdefault("status", "accepted")
        self.meta[clip_id] = m
        self.save()
        return len(Xh)

    def remove(self, clip_id):
        keep = self.ids != clip_id
        if keep.all():
            return False
        self.Xh, self.Xw, self.y = self.Xh[keep], self.Xw[keep], self.y[keep]
        self.ids, self.wt = self.ids[keep], self.wt[keep]
        self.meta.pop(clip_id, None)
        if self.n_windows == 0:
            self.reset()
        else:
            self.save()
        return True

    # ------------------------------------------------------------------ contradiction check
    def conflicts(self, truth, Xh, Xw=None, scaler_h=None, scaler_w=None, min_share=0.25):
        """Earlier teaching that says the OPPOSITE about (almost) the same audio.

        Returns a list of {'id', 'file', 'truth'} - empty when nothing contradicts."""
        if self.n_windows == 0:
            return []
        label = 1 if truth == "fake" else 0
        opp = self.y != label
        if not opp.any():
            return []
        Q = None
        if Xw is not None and len(Xw) and self.Xw.size and np.asarray(Xw).shape[1] == self.Xw.shape[1]:
            valid = ~np.isnan(self.Xw).any(axis=1) & opp
            if valid.any():
                Q, M, ids, sc = np.asarray(Xw, dtype=np.float32), self.Xw[valid], self.ids[valid], scaler_w
        if Q is None:
            if np.asarray(Xh).shape[1] != self.Xh.shape[1]:
                return []
            Q, M, ids, sc = np.asarray(Xh, dtype=np.float32), self.Xh[opp], self.ids[opp], scaler_h
        if sc is not None:
            Q, M = sc.transform(Q), sc.transform(M)
        S = _unit(Q) @ _unit(M).T
        best = S.argmax(axis=1)
        hit = S.max(axis=1) >= SIM_SAME
        found = {}
        hit_ids = ids[best[hit]]                       # which taught CLIP each close window belongs to
        for cid in np.unique(hit_ids):
            if float((hit_ids == cid).sum()) / len(Q) >= min_share:
                cid = str(cid)
                found[cid] = {"id": cid, "file": self.meta.get(cid, {}).get("filename", cid),
                              "truth": self.meta.get(cid, {}).get("truth", "?")}
        return list(found.values())

    # ------------------------------------------------------------------ use
    def adjust(self, p_ens, Xh, Xw=None, scaler_h=None, scaler_w=None, strength=0.7):
        """Blend the ensemble's per-window probabilities with what the user taught.

        Returns (new_probs, info). info['influence'] is the average weight memory got (0..1)."""
        p_ens = np.asarray(p_ens, dtype=float)
        info = {"used": False, "influence": 0.0, "p_mem": None, "clips": self.n_clips, "space": None}
        if self.n_windows == 0 or strength <= 0 or len(p_ens) == 0:
            return p_ens, info

        space = "h"
        Q = M = None
        y = self.y.astype(float)
        wt = self.wt.astype(float)
        if Xw is not None and len(Xw) and self.Xw.size:
            valid = ~np.isnan(self.Xw).any(axis=1)
            if valid.any() and self.Xw.shape[1] == np.asarray(Xw).shape[1]:
                space = "w"
                Q = np.asarray(Xw, dtype=np.float32)
                M = self.Xw[valid]
                y, wt = y[valid], wt[valid]
                sc = scaler_w
        if space == "h":
            Q = np.asarray(Xh, dtype=np.float32)
            M = self.Xh
            sc = scaler_h
            if Q.shape[1] != M.shape[1]:
                return p_ens, info
        if sc is not None:
            Q, M = sc.transform(Q), sc.transform(M)
        Q, M = _unit(Q), _unit(M)

        S = Q @ M.T                                         # (windows, memory)
        k = min(TOP_K, S.shape[1])
        top = np.argpartition(-S, k - 1, axis=1)[:, :k]
        s_top = np.take_along_axis(S, top, axis=1)
        w = np.exp((s_top - s_top.max(axis=1, keepdims=True)) / TEMP)
        p_mem = (w * y[top]).sum(axis=1) / w.sum(axis=1)
        trust = (w * wt[top]).sum(axis=1) / w.sum(axis=1)   # how much the closest teachings are trusted
        s_max = s_top.max(axis=1)
        s0 = SIM_START[space]
        conf = np.clip((s_max - s0) / (1.0 - s0), 0.0, 1.0)
        c = np.clip(strength, 0.0, 1.0) * MAX_INFLUENCE * conf * trust
        new = (1 - c) * p_ens + c * p_mem
        info.update(used=bool(c.max() > 0.15), influence=float(c.mean()), space=space,
                    p_mem=float(np.average(p_mem, weights=c + 1e-9)) if c.sum() > 0 else None)
        return new, info
