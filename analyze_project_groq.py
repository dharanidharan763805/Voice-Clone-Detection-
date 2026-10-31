"""
analyze_project_groq.py

Same as analyze_project.py (runs train.py + train_cnn.py, reads ensemble.json),
but at the end it also sends the results to Groq's free API and asks for a
short, plain-language CONFIDENCE summary -- not a long essay.

Groq's free tier needs no credit card. Get a key at https://console.groq.com

SETUP (one-time):
  1. pip install groq
  2. Go to https://console.groq.com, sign in with Google, click "API Keys" ->
     "Create API Key", copy it.
  3. Set it as an environment variable before running, e.g. in cmd:
         set GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxx
     (or set it permanently via Windows "Environment Variables", like you did for ffmpeg)

USAGE:
  python analyze_project_groq.py
  python analyze_project_groq.py --data data --out models --epochs 10
  python analyze_project_groq.py --skip-train     (just re-read existing models/ensemble.json)

If GROQ_API_KEY is not set, the script still prints the normal numeric
report -- it just skips the AI confidence summary and tells you how to enable it.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def run_step(cmd, label):
    print(f"\n{'='*70}\n>>> {label}\n{'='*70}")
    print("Running:", " ".join(cmd))
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\n[FAILED] {label} exited with code {result.returncode}.")
        print("Fix the error above, then re-run this script.")
        sys.exit(result.returncode)
    print(f"[OK] {label} finished.")


def fmt_pct(x):
    return f"{x*100:.1f}%" if isinstance(x, (int, float)) else "n/a"


def print_numeric_report(data):
    val = data.get("val_metrics", {})
    print(f"\n{'='*70}\nNUMERIC REPORT\n{'='*70}\n")
    order = ["rf", "knn", "cnn", "ensemble"]
    header = f"{'Model':<10}{'Samples':>9}{'Accuracy':>11}{'AUC':>9}{'EER':>9}{'Precision':>11}{'Recall':>9}"
    print(header)
    print("-" * len(header))
    for name in order:
        m = val.get(name)
        if not m:
            continue
        print(
            f"{name:<10}{m.get('n', 'n/a'):>9}"
            f"{fmt_pct(m.get('accuracy')):>11}"
            f"{m.get('auc', float('nan')):>9.3f}"
            f"{fmt_pct(m.get('eer')):>9}"
            f"{fmt_pct(m.get('precision')):>11}"
            f"{fmt_pct(m.get('recall')):>9}"
        )


def get_ai_confidence_summary(data):
    """Send ensemble.json to Groq (free tier) and ask for a short confidence summary only."""
    try:
        from groq import Groq
    except ImportError:
        print("\n[AI summary skipped] The 'groq' package is not installed.")
        print("Run:  pip install groq")
        return

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("\n[AI summary skipped] GROQ_API_KEY is not set.")
        print("Get a free key at https://console.groq.com, then set it:")
        print("   set GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxx")
        return

    client = Groq(api_key=api_key)

    prompt = f"""Here is the ensemble.json result from training a deepfake voice
detector (RF + KNN + CNN models, binary real-vs-fake classification).

{json.dumps(data, indent=2)}

Give ONLY a short confidence summary -- max 5 lines, plain language, no long
explanation, no essay. Just: overall confidence level (e.g. low/medium/high),
the key number that matters most, and one honest caveat if there is one."""

    # Groq renames/retires free chat models fairly often, so instead of a single
    # hardcoded name, try a short list of likely candidates in order, and fall
    # back to whatever the account's /models endpoint actually offers.
    candidates = [
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "groq/compound-mini",
        "groq/compound",
    ]
    try:
        live = [m.id for m in client.models.list().data]
        for m in live:
            if m not in candidates:
                candidates.append(m)
    except Exception:
        live = None

    last_err = None
    for model_name in candidates:
        try:
            resp = client.chat.completions.create(
                model=model_name,
                max_tokens=300,
                messages=[{"role": "user", "content": prompt}],
            )
            text = resp.choices[0].message.content
            print(f"\n{'='*70}\nAI CONFIDENCE SUMMARY (via Groq, model: {model_name})\n{'='*70}\n")
            print(text.strip())
            print(f"\n{'='*70}\n")
            return
        except Exception as e:
            last_err = e
            continue

    print(f"\n[AI summary failed] No working model found. Last error: {last_err}")
    if live:
        print("Models your account can currently see:", ", ".join(live))


def main():
    ap = argparse.ArgumentParser(description="Train models and get a free AI confidence summary via Groq.")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="models")
    ap.add_argument("--epochs", default="10")
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    ensemble_path = out_dir / "ensemble.json"

    if not args.skip_train:
        run_step([sys.executable, "-m", "src.train", "--data", args.data, "--out", args.out],
                  "Training RF + KNN")
        run_step([sys.executable, "-m", "src.train_cnn", "--data", args.data,
                   "--epochs", args.epochs, "--out", args.out],
                  "Training CNN")
    else:
        print("Skipping training (--skip-train), reading existing results only.")

    if not ensemble_path.exists():
        print(f"\n[ERROR] {ensemble_path} not found. Training may not have completed.")
        sys.exit(1)

    data = json.loads(ensemble_path.read_text(encoding="utf-8"))
    print_numeric_report(data)
    get_ai_confidence_summary(data)


if __name__ == "__main__":
    main()
