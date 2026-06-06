import numpy as np
import soundfile as sf
from tqdm import tqdm
import argparse
import glob
import json
import os
import time
from pathlib import Path
from phoneme_viseme_map import PHONEME_TO_VISEME, NUM_VISEMES, VISEME_NAMES
from train import extract_mfcc, build_context, HOP_LEN, TARGET_SR


def frames_from_segments(segments: list[tuple[float, float, str]],num_frames: int) -> np.ndarray:
    """
    Convert phoneme to viseme (ye match CC)
    """
    labels = np.zeros(num_frames, dtype=np.int64)
    hop_sec = HOP_LEN / TARGET_SR      # 0.01 s per frame
    for t0, t1, ph in segments:
        fi0 = max(0, int(round(t0 / hop_sec)))
        fi1 = min(num_frames, int(round(t1 / hop_sec)))
        vis = PHONEME_TO_VISEME.get(ph, 0)
        labels[fi0:fi1] = vis 
    return labels


def load_mono_float32(path: str) -> tuple[np.ndarray, int]:
    """Load any audio file as mono float32 numpy array."""
    samples, sr = sf.read(path, dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    return samples, sr


def process_utterance(samples: np.ndarray, sr: int,
                        segments: list[tuple[float, float, str]]) -> tuple[np.ndarray, np.ndarray] | None:
    """MFCC extraction + label assignment for one utterance."""
    if len(samples) < 400:
        return None
    mfcc = extract_mfcc(samples, sr)
    ctx = build_context(mfcc)
    labels = frames_from_segments(segments, len(mfcc))
    return ctx, labels

#TIMIT Dataset Loading
def read_phn(path: str) -> list[tuple[float, float, str]]:
    segs = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 3:
                start_s, end_s = int(parts[0]), int(parts[1])
                ph = parts[2].lower()
                # Convert TIMIT sample indices -> seconds (TIMIT is 16 kHz)
                segs.append((start_s / 16000, end_s / 16000, ph))
    return segs #return list of start,end,phoneme tuples

def load_timit(root: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load TIMIT TRAIN/ and TEST/ splits, extract MFCC features + viseme labels, and return as numpy arrays."""
    root = Path(root)
    all_X_tr, all_y_tr = [], []
    all_X_va, all_y_va = [], []

    for split_name, is_val in [("TRAIN", False), ("TEST", True)]:
        wav_files = sorted(glob.glob(str(root / split_name / "**" / "*.WAV"), recursive=True))
        if not wav_files:
            wav_files = sorted(glob.glob(str(root / split_name / "**" / "*.wav"), recursive=True))
        if not wav_files:
            raise FileNotFoundError(f"No WAV files found under {root / split_name}")

        print(f"  TIMIT {split_name}: {len(wav_files)} utterances")
        for wav_path in tqdm(wav_files, desc=f"  TIMIT/{split_name}", unit="utt", leave=False):
            phn_path = wav_path.replace(".WAV", ".PHN").replace(".wav", ".phn")
            if not os.path.exists(phn_path):
                continue
            try:
                samples, sr = load_mono_float32(wav_path)
            except Exception:
                continue

            segs = read_phn(phn_path)
            result = process_utterance(samples, sr, segs)
            if result is None:
                continue
            X, y = result
            if is_val:
                all_X_va.append(X); all_y_va.append(y)
            else:
                all_X_tr.append(X); all_y_tr.append(y)

    return (concat(all_X_tr), concat(all_y_tr),
            concat(all_X_va), concat(all_y_va))


# --- Utilities --------------

def concat(arrays: list[np.ndarray]) -> np.ndarray:
    if not arrays:
        raise ValueError("No data collected - check dataset path and structure.")
    return np.concatenate(arrays, axis=0)


def save(out_dir: str, X_tr, y_tr, X_va, y_va):
    'save npy and json files'
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "X_train.npy", X_tr.astype(np.float32))
    np.save(out_dir / "y_train.npy", y_tr.astype(np.int64))
    np.save(out_dir / "X_val.npy", X_va.astype(np.float32))
    np.save(out_dir / "y_val.npy", y_va.astype(np.int64))

    # Stats
    counts = np.bincount(y_tr, minlength=NUM_VISEMES).tolist()
    stats = {
        "train_frames": int(len(y_tr)),
        "val_frames": int(len(y_va)),
        "viseme_counts_train": {VISEME_NAMES[i]: counts[i] for i in range(NUM_VISEMES)},
    }
    with open(out_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\nSaved to {out_dir}")
    print(f"  X_train: {X_tr.shape}  y_train: {y_tr.shape}")
    print(f"  X_val: {X_va.shape}  y_val: {y_va.shape}")

    print("\nViseme distribution (train):")
    for i, c in enumerate(counts):
        print(f"  {VISEME_NAMES[i]:4s} : {c:7d} frames  ({c/len(y_tr)*100:5.2f}%)")


# --- CLI -------
def main():
    parser = argparse.ArgumentParser(
        description="Build MFCC lipsync dataset from TIMIT"
    )
    parser.add_argument("--timit", metavar="PATH", required=True,
                        help="Path to TIMIT root (has TRAIN/ and TEST/)")
    parser.add_argument("--out_dir", default="./data",
                        help="Output directory for .npy arrays (default: ./data)")
    args = parser.parse_args()

    t0 = time.time()

    print(f"\n[TIMIT] Loading from {args.timit} ...")
    X_tr, y_tr, X_va, y_va = load_timit(args.timit) #load TIMIT, extract MFCCs and viseme labels, and return as numpy arrays

    save(args.out_dir, X_tr, y_tr, X_va, y_va)

    print(f"\nTotal time: {time.time() - t0:.0f}s")
    print(f"\nNext step:")
    print(f"  python train.py --data_dir {args.out_dir} --epochs 20 --output viseme_model.pt")


if __name__ == "__main__":
    main() #takes --timit path and --out_dir to save 
