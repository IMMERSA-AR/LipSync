#!/usr/bin/env python3
"""
word_viseme_align.py
------------------------------
Shows exactly which visemes the model predicts for each word and phoneme.

Usage
------─
  # If you know the transcript:
  python word_viseme_align.py test.wav --onnx viseme_model.onnx \
      --transcript "Welcome to the Faculty of Engineering."

  # Auto-transcribe with Whisper (no transcript needed):
  python word_viseme_align.py test.wav --onnx viseme_model.onnx

  # Use a pre-generated CSV instead of re-running the model:
  python word_viseme_align.py test.wav --csv probs_onnx.csv

  # Save an HTML timeline you can open in a browser:
  python word_viseme_align.py test.wav --onnx viseme_model.onnx --html timeline.html

Install once:
  pip install openai-whisper
  (whisper also needs ffmpeg: https://ffmpeg.org/download.html)
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import librosa
import soundfile as sf
import onnxruntime as ort

from phoneme_viseme_map import VISEME_NAMES, PHONEME_TO_VISEME
from train import extract_mfcc, build_context, HOP_LEN, TARGET_SR

HOP_SEC = HOP_LEN / TARGET_SR   # 0.01 s per frame


# --- Model inference ---------------------------------------------------------------------------------------─

def run_onnx(onnx_path, wav_path):
    samples, sr = sf.read(wav_path, dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    mfcc = extract_mfcc(samples, sr)
    ctx  = build_context(mfcc)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    x    = ctx[None].astype(np.float32)
    out  = sess.run(None, {sess.get_inputs()[0].name: x})[0].squeeze(0)
    return out   # [T, 15]


def load_csv(csv_path):
    probs = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            probs.append([float(row[n]) for n in VISEME_NAMES])
    return np.array(probs, dtype=np.float32)


# --- Word timestamps ---------------------------------------------------------------------------------------─

def _load_audio_for_whisper(wav_path):
    """
    Load a WAV with soundfile and resample to 16 kHz (Whisper's expected rate).
    This avoids the ffmpeg dependency that whisper.load_audio() requires.
    """
    samples, sr = sf.read(str(wav_path), dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if sr != 16000:
        samples = librosa.resample(samples, orig_sr=sr, target_sr=16000)
    return samples


def get_word_timestamps_whisper(wav_path):
    """Use OpenAI Whisper to get per-word timestamps."""
    try:
        import whisper
    except ImportError:
        print("  whisper not installed. Run:  pip install openai-whisper")
        print("  Falling back to per-second view.\n")
        return None

    print("  Running Whisper (tiny model) for word timestamps…")
    # Pass numpy array directly so Whisper skips its internal load_audio (ffmpeg)
    audio_np = _load_audio_for_whisper(wav_path)
    model  = whisper.load_model("tiny")
    result = model.transcribe(audio_np, word_timestamps=True,
                              language="en", verbose=False)

    words = []
    for seg in result["segments"]:
        for w in seg.get("words", []):
            words.append({
                "word":  w["word"].strip(),
                "start": w["start"],
                "end":   w["end"],
            })
    print(f"  Whisper found {len(words)} words.\n")
    return words


def get_word_timestamps_from_transcript(wav_path, transcript):
    """
    When a transcript is provided, use Whisper with the transcript as a prompt
    so it aligns the known text instead of free-transcribing.
    (forced_align / torchaudio not required.)
    """
    try:
        import whisper
    except ImportError:
        print("  whisper not installed. Run:  pip install openai-whisper")
        return None

    print(f"  Transcript hint: \"{transcript[:60]}…\"")
    print("  Running Whisper (tiny) with transcript as initial_prompt…")
    audio_np = _load_audio_for_whisper(wav_path)
    model  = whisper.load_model("tiny")
    result = model.transcribe(audio_np,
                              word_timestamps=True,
                              language="en",
                              initial_prompt=transcript,
                              verbose=False)

    words = []
    for seg in result["segments"]:
        for w in seg.get("words", []):
            words.append({
                "word":  w["word"].strip(),
                "start": w["start"],
                "end":   w["end"],
            })
    print(f"  Whisper found {len(words)} words.\n")
    return words if words else None


def _phoneme_segs_to_word_segs(segs, transcript):
    """Convert (start, end, phoneme) list → (word, start, end) list."""
    # Very rough: split transcript into words and distribute phoneme segs evenly
    words_text = transcript.split()
    if not segs or not words_text:
        return None
    total_dur = segs[-1][1]
    per_word  = total_dur / len(words_text)
    return [{"word": w, "start": i * per_word, "end": (i+1) * per_word}
            for i, w in enumerate(words_text)]


def make_second_windows(total_frames):
    """Fallback: one window per second."""
    n = int(total_frames * HOP_SEC) + 1
    return [{"word": f"t={s}-{s+1}s", "start": float(s), "end": float(s+1)}
            for s in range(n)]


# --- Phoneme-level alignment (not available without forced_align) ---------------------

def get_phoneme_segments(wav_path, transcript):
    """Returns None — forced_align/torchaudio not required for word-level report."""
    return None


# --- Report ------------------------------------------------------------------------------------------------------

def frames_for_window(probs, t_start, t_end):
    f0 = max(0, int(t_start / HOP_SEC))
    f1 = min(len(probs), int(t_end   / HOP_SEC) + 1)
    if f0 >= f1:
        return None
    return probs[f0:f1]


def viseme_summary(window_probs):
    """Return sorted list of (viseme_idx, mean_prob, pct_top1) for a window."""
    mean_p = window_probs.mean(axis=0)          # [15]
    top1   = window_probs.argmax(axis=1)        # [T]
    counts = np.bincount(top1, minlength=15)
    pct    = counts / max(len(top1), 1)
    # Sort by % of frames where this viseme is top-1
    order  = np.argsort(-pct)
    return [(int(i), float(mean_p[i]), float(pct[i])) for i in order if pct[i] > 0.0]


def print_report(probs, windows, phoneme_segs=None):
    print(f"\n{'═'*72}")
    print(f"  Word / Phoneme   │  Time        │  Top visemes (% dominant frames)")
    print(f"{'─'*72}")

    for w in windows:
        wp = frames_for_window(probs, w["start"], w["end"])
        if wp is None:
            continue

        summary = viseme_summary(wp)
        # Show top-3 visemes
        top3 = summary[:3]
        vis_str = "  ".join(
            f"{VISEME_NAMES[i]}({pct*100:.0f}%)" for i, _, pct in top3
        )

        # Highlight problem visemes in brackets
        flags = ""
        top1_names = [VISEME_NAMES[i] for i, _, pct in summary if pct > 0.15]
        if "PP" not in top1_names and any(
            c in w["word"].upper() for c in ["M","P","B"]
        ):
            flags += " ⚠ PP missing"
        if "oh" not in top1_names and any(
            c in w["word"].upper() for c in ["O","OW","OA"]
        ):
            flags += " ⚠ oh missing"

        word_col  = f"  {w['word']:<16}"
        time_col  = f"  {w['start']:.2f}–{w['end']:.2f}s  "
        print(f"{word_col}│{time_col}│  {vis_str}{flags}")

        # If we have phoneme segments, show them indented under the word
        if phoneme_segs:
            word_segs = [s for s in phoneme_segs
                         if s[0] >= w["start"] - 0.02 and s[1] <= w["end"] + 0.02]
            for (ps, pe, ph) in word_segs:
                pp = frames_for_window(probs, ps, pe)
                if pp is None or len(pp) == 0:
                    continue
                gt_vis = PHONEME_TO_VISEME.get(ph.lower(), 0)
                pred_v = int(pp.argmax(axis=1).mean().round())
                match  = "✓" if pred_v == gt_vis else "✗"
                print(f"    /{ph:<6}/  "
                      f"{ps:.2f}–{pe:.2f}s  "
                      f"GT:{VISEME_NAMES[gt_vis]:<4} "
                      f"→ PRED:{VISEME_NAMES[pred_v]:<4} {match}")

    print(f"{'═'*72}\n")


# --- HTML timeline ------------------------------------------------------------------------------------------─

_VISEME_COLORS = [
    "#888",     # 0 sil
    "#FF6B00",  # 1 PP  orange
    "#FFD700",  # 2 FF
    "#FFD700",  # 3 TH
    "#FFD700",  # 4 DD
    "#FFD700",  # 5 kk
    "#FFD700",  # 6 CH
    "#FFD700",  # 7 SS
    "#FFD700",  # 8 nn
    "#FFD700",  # 9 RR
    "#44FF44",  # 10 aa
    "#44FF44",  # 11 E
    "#44FF44",  # 12 ih
    "#44DDFF",  # 13 oh cyan
    "#44DDFF",  # 14 ou
]

def save_html(probs, windows, html_path, total_dur):
    PX_PER_SEC = 80
    BAR_H      = 16
    LABEL_H    = 28
    MARGIN_L   = 80
    width      = int(total_dur * PX_PER_SEC) + MARGIN_L + 20
    height     = 15 * (BAR_H + 2) + LABEL_H + 60

    rows = ""
    for vi in range(15):
        y = LABEL_H + vi * (BAR_H + 2)
        # label
        rows += (f'<text x="{MARGIN_L-4}" y="{y+BAR_H-4}" '
                 f'text-anchor="end" font-size="11" fill="#ccc">'
                 f'{VISEME_NAMES[vi]}</text>\n')
        # per-frame coloured segments
        for t in range(len(probs)):
            p   = float(probs[t, vi])
            if p < 0.02: continue
            x   = MARGIN_L + int(t * HOP_SEC * PX_PER_SEC)
            w   = max(1, int(HOP_SEC * PX_PER_SEC))
            col = _VISEME_COLORS[vi]
            alpha = min(1.0, p * 2.5)
            rows += (f'<rect x="{x}" y="{y}" width="{w}" height="{BAR_H}" '
                     f'fill="{col}" opacity="{alpha:.2f}"/>\n')

    # Word boundary markers
    word_marks = ""
    for w in windows:
        x = MARGIN_L + int(w["start"] * PX_PER_SEC)
        word_marks += (f'<line x1="{x}" y1="{LABEL_H-4}" '
                       f'x2="{x}" y2="{height-20}" '
                       f'stroke="#555" stroke-width="1" stroke-dasharray="3,3"/>\n'
                       f'<text x="{x+2}" y="{LABEL_H-6}" font-size="10" '
                       f'fill="#aaa">{w["word"]}</text>\n')

    # Time axis ticks
    ticks = ""
    for s in range(int(total_dur) + 1):
        x = MARGIN_L + s * PX_PER_SEC
        ticks += (f'<line x1="{x}" y1="{height-20}" x2="{x}" y2="{height-14}" '
                  f'stroke="#666"/>'
                  f'<text x="{x}" y="{height-4}" text-anchor="middle" '
                  f'font-size="10" fill="#888">{s}s</text>\n')

    html = f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8">
<title>Viseme Timeline</title>
<style>
  body {{ background:#1a1a1a; font-family:monospace; padding:16px; }}
  h2   {{ color:#eee; }}
  p    {{ color:#aaa; font-size:13px; }}
  svg  {{ display:block; overflow-x:scroll; }}
  .legend {{ display:flex; gap:12px; flex-wrap:wrap; margin:8px 0; }}
  .chip   {{ padding:3px 8px; border-radius:3px; font-size:12px; color:#111; font-weight:bold; }}
</style>
</head><body>
<h2>Viseme Timeline</h2>
<p>Each row = one viseme. Colour intensity = probability (0→transparent, 1→solid).
   Orange = PP (M/P/B lips), Cyan = oh/ou (O/U rounding).</p>
<div class="legend">
  <span class="chip" style="background:#FF6B00">PP (M/P/B)</span>
  <span class="chip" style="background:#44DDFF">oh/ou (O/U)</span>
  <span class="chip" style="background:#44FF44">aa/E/ih (vowels)</span>
  <span class="chip" style="background:#FFD700">consonants</span>
  <span class="chip" style="background:#888;color:#eee">sil</span>
</div>
<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg">
{word_marks}
{rows}
{ticks}
</svg>
</body></html>"""

    Path(html_path).write_text(html, encoding="utf-8")
    print(f"  HTML timeline saved → {html_path}")
    print(f"  Open it in a browser to see per-frame viseme probabilities.\n")


# --- Main ---------------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Show which visemes the model predicts per word"
    )
    ap.add_argument("audio",         help="WAV file")
    ap.add_argument("--onnx",        help="ONNX model path")
    ap.add_argument("--csv",         help="Pre-generated probs CSV (skips model run)")
    ap.add_argument("--transcript",  help="Known transcript text (enables phoneme alignment)")
    ap.add_argument("--html",        help="Save interactive HTML timeline to this path")
    ap.add_argument("--no_whisper",  action="store_true",
                    help="Skip Whisper; use per-second windows instead")
    args = ap.parse_args()

    if not args.onnx and not args.csv:
        ap.error("Provide --onnx or --csv")

    # --- Load probabilities ------------------------------------------------------------------------
    if args.csv:
        print(f"[1] Loading probs from {args.csv}…")
        probs = load_csv(args.csv)
    else:
        print(f"[1] Running ONNX model on {args.audio}…")
        probs = run_onnx(args.onnx, args.audio)

    T         = len(probs)
    total_dur = T * HOP_SEC
    print(f"  {T} frames  ({total_dur:.2f}s)\n")

    # --- Get word timestamps ---------------------------------------------------------------------─
    print("[2] Getting word timestamps…")

    phoneme_segs = None
    if args.transcript:
        print(f"  Transcript: \"{args.transcript}\"")
        windows      = get_word_timestamps_from_transcript(args.audio, args.transcript)
        phoneme_segs = get_phoneme_segments(args.audio, args.transcript)
    elif args.no_whisper:
        windows = None
    else:
        windows = get_word_timestamps_whisper(args.audio)

    if windows is None:
        print("  Using per-second windows (pass --transcript or install whisper for word-level).")
        windows = make_second_windows(T)

    # --- Print report ---------------------------------------------------------------------------------
    print("[3] Per-word viseme report:")
    print_report(probs, windows, phoneme_segs)

    # --- Problem viseme summary ------------------------------------------------------------------
    print("--- Problem analysis ---------------------------------------------------------------------")
    pp_frames  = (probs.argmax(axis=1) == 1).sum()
    oh_frames  = (probs.argmax(axis=1) == 13).sum()
    sil_frames = (probs.argmax(axis=1) == 0).sum()

    print(f"  PP  (M/P/B lips) dominant in {pp_frames:4d} / {T} frames  "
          f"({100*pp_frames/T:.1f}%)")
    print(f"  oh  (O rounding) dominant in {oh_frames:4d} / {T} frames  "
          f"({100*oh_frames/T:.1f}%)")
    print(f"  sil (silence)    dominant in {sil_frames:4d} / {T} frames  "
          f"({100*sil_frames/T:.1f}%)")

    # Check if PP is being swallowed by nn
    pp_mean  = probs[:, 1].mean()
    nn_mean  = probs[:, 8].mean()
    oh_mean  = probs[:, 13].mean()
    print(f"\n  Mean probability across ALL frames:")
    print(f"    PP  (1) = {pp_mean:.4f}   ← should spike > 0.4 on M/P/B syllables")
    print(f"    nn  (8) = {nn_mean:.4f}   ← if higher than PP, model may confuse m↔n")
    print(f"    oh (13) = {oh_mean:.4f}   ← should spike > 0.4 on O/AO syllables")

    if nn_mean > pp_mean * 1.5:
        print("\n  ⚠  nn mean >> PP mean: the model is likely confusing 'm' with 'n'.")
        print("     Both are nasals with similar MFCC profiles.")
        print("     Fix: boost perVisemeMultiplier[1] (PP) in Unity to compensate.")

    # --- HTML output ---------------------------------------------------------------------------------─
    if args.html:
        print(f"\n[4] Saving HTML timeline…")
        save_html(probs, windows, args.html, total_dur)

    print("Done.")


if __name__ == "__main__":
    main()
