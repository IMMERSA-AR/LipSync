#!/usr/bin/env python3
"""
inspect_audio.py — Run the trained viseme model on a WAV file and dump
                   per-frame viseme probabilities for inspection.

Use this to find out *why* the model behaves a certain way on real audio
without involving Unity at all.

Three modes:
    --checkpoint viseme_model.pt              run full PyTorch model (has Transformer)
    --onnx       viseme_model.onnx            run deployed ONNX model (no Transformer)
    (both)                                    run both and report disagreement

Outputs:
    - Per-second top-viseme tape (one line per second of audio)
    - Overall viseme distribution (% of frames where each viseme is dominant)
    - Confidence histogram
    - Optional full CSV (all 15 probs per frame) via --csv out.csv

Examples:
    python inspect_audio.py speech.wav --checkpoint viseme_model.pt
    python inspect_audio.py tts_clip.wav --onnx viseme_model.onnx --csv probs.csv
    python inspect_audio.py tts_clip.wav --checkpoint viseme_model.pt \
                                         --onnx viseme_model.onnx
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import onnxruntime as ort

from train import (extract_mfcc, build_context,
                   VisemeClassifierBiLSTM,
                   INPUT_DIM, NUM_VISEMES, HOP_LEN, TARGET_SR)
from phoneme_viseme_map import VISEME_NAMES


def load_audio(path):
    samples, sr = sf.read(path, dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    print(f"  Audio       : {path}")
    print(f"  Sample rate : {sr} Hz")
    print(f"  Duration    : {len(samples)/sr:.2f} s  ({len(samples)} samples)")
    print(f"  Peak / RMS  : {np.abs(samples).max():.3f} / {np.sqrt((samples**2).mean()):.3f}")
    return samples, sr


def run_pt(checkpoint_path, ctx):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    model = VisemeClassifierBiLSTM(
        input_dim         = ckpt.get("input_dim",         INPUT_DIM),
        hidden_dim        = ckpt.get("hidden_dim",        256),
        num_lstm_layers   = ckpt.get("num_lstm_layers",   2),
        num_visemes       = ckpt.get("num_visemes",       NUM_VISEMES),
        dropout           = ckpt.get("dropout",           0.3),
        use_transformer   = ckpt.get("use_transformer",   True),
        transformer_layers= ckpt.get("transformer_layers",2),
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    with torch.no_grad():
        x = torch.from_numpy(ctx).float().unsqueeze(0)   # [1, T, 200]
        out = model(x).squeeze(0).numpy()                 # [T, 15]

    print(f"  PT  arch=bilstm  trained_acc={ckpt.get('acc', 0.0):.4f}  "
          f"transformer={ckpt.get('use_transformer', False)}")
    return out


def run_onnx(onnx_path, ctx):
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    x = ctx[None, :, :].astype(np.float32)               # [1, T, 195]
    out = sess.run(None, {inp_name: x})[0]               # [1, T, 15]
    print(f"  ONNX input  : {sess.get_inputs()[0].shape}")
    print(f"  ONNX output : {sess.get_outputs()[0].shape}")
    return out.squeeze(0)                                 # [T, 15]


# --- Reporting ------------------------------------------------------------------------------------------------

def report(probs, label):
    """Pretty-print summary stats for a [T, 15] viseme probability matrix."""
    T = probs.shape[0]
    hop_sec = HOP_LEN / TARGET_SR        # 0.01 s

    top1   = probs.argmax(axis=1)
    conf   = probs.max(axis=1)

    print(f"\n--- {label} — {T} frames ({T*hop_sec:.2f} s) ------------------------─")

    # Per-viseme dominance
    print("  Viseme dominance (% of frames where viseme is top-1):")
    counts = np.bincount(top1, minlength=NUM_VISEMES)
    for i, (name, c) in enumerate(zip(VISEME_NAMES, counts)):
        pct = 100 * c / T
        bar = "█" * int(pct / 2)
        print(f"    {i:2d} {name:4s}  {c:5d} ({pct:5.1f}%)  {bar}")

    # Confidence buckets
    print("\n  Confidence distribution (top-1 probability):")
    for lo, hi in [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]:
        mask = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
        pct = 100 * mask.sum() / T
        bar = "█" * int(pct / 2)
        print(f"    [{lo:.1f}-{hi:.1f}]  {mask.sum():5d} ({pct:5.1f}%)  {bar}")
    print(f"    Mean confidence : {conf.mean():.3f}")
    print(f"    Median entropy  : {(-(probs * np.log(probs + 1e-10)).sum(axis=1)).mean():.3f}  "
          f"(0=peaked, ln15≈2.71=uniform)")

    # Per-second tape — top viseme each second, with confidence
    print("\n  Per-second top-1 tape (avg over each 1-s window):")
    sec_per_frame = hop_sec
    n_seconds = int(T * sec_per_frame) + 1
    for s in range(n_seconds):
        f0 = int(s     / sec_per_frame)
        f1 = int((s+1) / sec_per_frame)
        if f0 >= T: break
        f1 = min(f1, T)
        win_top  = np.bincount(top1[f0:f1], minlength=NUM_VISEMES).argmax()
        win_conf = conf[f0:f1].mean()
        print(f"    t={s:3d}-{s+1:<3d}s  → viseme {win_top:2d} {VISEME_NAMES[win_top]:4s}  "
              f"avg_conf={win_conf:.2f}")


def compare(pt, onnx_p):
    """Compare PT vs ONNX outputs frame by frame."""
    T = min(len(pt), len(onnx_p))
    pt, onnx_p = pt[:T], onnx_p[:T]
    print("\n--- PT vs ONNX comparison ---------------------------------------------")
    print(f"  Top-1 agreement   : {(pt.argmax(1) == onnx_p.argmax(1)).mean()*100:.2f} %")
    print(f"  Mean abs prob diff: {np.abs(pt - onnx_p).mean():.4f}")
    print(f"  Max  abs prob diff: {np.abs(pt - onnx_p).max():.4f}")
    print(f"  Mean KL(pt||onnx) : {(pt * (np.log(pt + 1e-10) - np.log(onnx_p + 1e-10))).sum(1).mean():.4f}")
    if (pt.argmax(1) == onnx_p.argmax(1)).mean() < 0.95:
        print("  ⚠  Large disagreement: the Transformer-stripped ONNX is materially different.")
        print("     Consider re-training with --no_transformer so train and deploy match.")


def save_csv(probs, path, label):
    header = "frame,time_s," + ",".join(VISEME_NAMES) + ",top1,top1_name,top1_prob"
    hop_sec = HOP_LEN / TARGET_SR
    with open(path, "w") as f:
        f.write(header + "\n")
        for t in range(len(probs)):
            top = int(probs[t].argmax())
            row = [str(t), f"{t*hop_sec:.4f}"]
            row += [f"{p:.4f}" for p in probs[t]]
            row += [str(top), VISEME_NAMES[top], f"{probs[t,top]:.4f}"]
            f.write(",".join(row) + "\n")
    print(f"  CSV ({label}) → {path}")


# --- Main ------------------------------------------------------------------------------------------------------─

def main():
    ap = argparse.ArgumentParser(description="Inspect viseme model output on a WAV")
    ap.add_argument("audio",        help="Path to WAV file")
    ap.add_argument("--checkpoint", help="Path to .pt checkpoint (full model)")
    ap.add_argument("--onnx",       help="Path to .onnx file (deployed model)")
    ap.add_argument("--csv",        help="Save full per-frame CSV(s) to this path "
                                         "(one file per model — '_pt'/'_onnx' suffixed)")
    args = ap.parse_args()

    if not args.checkpoint and not args.onnx:
        sys.exit("error: pass --checkpoint and/or --onnx")

    print("[1] Loading audio...")
    samples, sr = load_audio(args.audio)

    print("\n[2] Extracting features...")
    mfcc = extract_mfcc(samples, sr)
    ctx  = build_context(mfcc)
    print(f"  MFCC frames : {mfcc.shape[0]}  (39-dim)")
    print(f"  Context     : {ctx.shape[0]} × {ctx.shape[1]}")

    pt_out = onnx_out = None

    if args.checkpoint:
        print("\n[3a] Running .pt (full model w/ Transformer)...")
        pt_out = run_pt(args.checkpoint, ctx)
        report(pt_out, "PT  (full model)")
        if args.csv:
            save_csv(pt_out, args.csv.replace(".csv", "_pt.csv"), "pt")

    if args.onnx:
        print("\n[3b] Running .onnx (deployed, Transformer stripped)...")
        onnx_out = run_onnx(args.onnx, ctx)
        report(onnx_out, "ONNX (deployed)")
        if args.csv:
            save_csv(onnx_out, args.csv.replace(".csv", "_onnx.csv"), "onnx")

    if pt_out is not None and onnx_out is not None:
        compare(pt_out, onnx_out)

    print("\nDone.")


if __name__ == "__main__":
    main()
