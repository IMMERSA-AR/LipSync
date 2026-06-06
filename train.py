import argparse
import os
import glob
import random
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report
from tqdm import tqdm

from phoneme_viseme_map import PHONEME_TO_VISEME, NUM_VISEMES, VISEME_NAMES
# MFCC feature extraction lives in features.py
from features import TARGET_SR, HOP_LEN, INPUT_DIM, extract_mfcc, build_context

SEQ_LEN = 200   # frames per training sequence (~2 s of audio)


# TIMIT loader (used when --timit_root is given)

def read_phn(path):
    segs = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 3:
                segs.append((int(parts[0]), int(parts[1]), parts[2].lower()))
    return segs

def load_timit_split(root, split, max_files=None):
    wav_files = sorted(glob.glob(os.path.join(root, split, "**", "*.WAV"), recursive=True))
    if not wav_files:
        wav_files = sorted(glob.glob(os.path.join(root, split, "**", "*.wav"), recursive=True))
    if not wav_files:
        raise FileNotFoundError(f"No WAV files under {root}/{split}")
    if max_files:
        wav_files = wav_files[:max_files]

    all_X, all_y = [], []
    for wav_path in tqdm(wav_files, desc=f"Loading {split}", unit="file"):
        phn_path = wav_path.replace(".WAV", ".PHN").replace(".wav", ".phn")
        if not os.path.exists(phn_path):
            continue
        try:
            samples, sr = sf.read(wav_path, dtype="float32")
            if samples.ndim > 1:
                samples = samples.mean(axis=1)
        except Exception as e:
            print(f"  WARNING: {wav_path}: {e}")
            continue

        mfcc = extract_mfcc(samples, sr)
        ctx = build_context(mfcc)
        segs = read_phn(phn_path)
        T = len(mfcc)
        labels = np.zeros(T, dtype=np.int64)
        hop_sec = HOP_LEN / TARGET_SR
        for s0, s1, ph in segs:
            f0 = int(round(s0 / TARGET_SR / hop_sec))
            f1 = int(round(s1 / TARGET_SR / hop_sec))
            labels[f0:f1] = PHONEME_TO_VISEME.get(ph, 0)
        all_X.append(ctx)
        all_y.append(labels)

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    print(f"  {split}: {len(wav_files)} files -> {X.shape[0]:,} frames")
    return X, y


# Model

class VisemeClassifierBiLSTM(nn.Module):
    'BiLSTM-based viseme classifier with  Transformer encoder.'
    def __init__(self,
                 input_dim = INPUT_DIM,
                 hidden_dim = 256,
                 num_lstm_layers = 2,
                 num_visemes = NUM_VISEMES,
                 dropout = 0.3,
                 use_transformer = True,
                 transformer_layers = 2,# number of transformer encoder layers
                 transformer_heads = 8):
        super().__init__()

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        # BiLSTM
        self.bilstm = nn.LSTM(
            input_size = 128,
            hidden_size = hidden_dim,          # 256 per direction
            num_layers = num_lstm_layers,
            batch_first = True,
            bidirectional = True,
            dropout = dropout if num_lstm_layers > 1 else 0.0,
        )
        lstm_out = hidden_dim * 2

        # Transformer encoder
        self.use_transformer = use_transformer
        if use_transformer:
            enc_layer = nn.TransformerEncoderLayer(
                d_model = lstm_out,
                nhead = transformer_heads,
                dim_feedforward = lstm_out * 2,
                dropout = dropout,
                batch_first = True,
                norm_first = True,           # pre-norm: more stable
            )
            self.transformer = nn.TransformerEncoder(
                enc_layer, num_layers=transformer_layers
            )

        # Output head
        #Map the output to the 15 visemes and apply softmax to get probabilities
        self.head = nn.Sequential(
            nn.LayerNorm(lstm_out),
            nn.Dropout(dropout),
            nn.Linear(lstm_out, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_visemes),
            nn.Softmax(dim=-1),
        )

    def forward(self, x):
        x = self.input_proj(x)
        x, _ = self.bilstm(x)
        if self.use_transformer:
            x = self.transformer(x)
        return self.head(x)


# Dataset

class SequenceDataset(Dataset):
    """
    Chunks a flat [N, 200] feature array into [N//T, T, 200] sequences.
    The last partial sequence is discarded.
    """
    def __init__(self, X, y, seq_len=SEQ_LEN):
        N = (len(X) // seq_len) * seq_len
        self.X = torch.from_numpy(X[:N]).float().reshape(-1, seq_len, X.shape[1])
        self.y = torch.from_numpy(y[:N]).long().reshape(-1, seq_len)

    def __len__(self):       return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]


# Utilities

def compute_class_weights(y):
    counts = np.bincount(y.reshape(-1), minlength=NUM_VISEMES).astype(np.float32)
    counts = np.maximum(counts, 1)
    weights = 1.0 / counts
    weights /= weights.sum()
    weights *= NUM_VISEMES
    return torch.tensor(weights, dtype=torch.float32)


def load_numpy_split(data_dir):
    'load pre-extracted features built in build_dataset.py'
    d = Path(data_dir)
    X_train = np.load(d / "X_train.npy")
    y_train = np.load(d / "y_train.npy")
    X_val = np.load(d / "X_val.npy")
    y_val = np.load(d / "y_val.npy")
    print(f"  train : {X_train.shape[0]:,} frames")
    print(f"  val   : {X_val.shape[0]:,} frames")
    return X_train, y_train, X_val, y_val


def train_epoch_seq(model, loader, optimizer, criterion, device, clip_grad=1.0):
    'Each train for one epoch'
    model.train()
    total_loss, total_n = 0.0, 0
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        optimizer.zero_grad()

        probs = model(X_batch)
        B, T, C = probs.shape
        log_probs = torch.log(probs.reshape(B*T, C) + 1e-10)
        loss = criterion(log_probs, y_batch.reshape(B*T))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()
        total_loss += loss.item() * B * T
        total_n += B * T
    return total_loss / total_n


@torch.no_grad()#evaluate the model on the val dataset without computing gradients
def evaluate_seq(model, loader, device):
    model.eval()
    correct = total = 0
    for X_b, y_b in loader:
        probs = model(X_b.to(device))
        preds = probs.argmax(dim=-1).reshape(-1).cpu()
        labels = y_b.reshape(-1)
        correct += (preds == labels).sum().item()
        total += labels.numel()
    return correct / total


# Main

def main():
    parser = argparse.ArgumentParser(description="Train MFCC to viseme classifier")

    # TIMIT Data source
    data_group = parser.add_mutually_exclusive_group(required=True)
    data_group.add_argument("--data_dir", metavar="PATH", help="Pre-built .npy arrays from build_dataset.py")
    data_group.add_argument("--timit_root", metavar="PATH", help="TIMIT root with TRAIN/ and TEST/ sub-dirs")

    # Architecture (BiLSTM + Transformer encoder)
    parser.add_argument("--hidden_dim", type=int, default=256,
                        help="BiLSTM hidden size per direction (default: 256)")
    parser.add_argument("--lstm_layers", type=int, default=2)
    parser.add_argument("--no_transformer", action="store_true",
                        help="Disable Transformer encoder (BiLSTM only)")
    parser.add_argument("--transformer_layers", type=int, default=2)
    # Training
    parser.add_argument("--output", default="viseme_model.pt")
    parser.add_argument("--epochs", type=int, default=30)#inital epochs to be 30
    parser.add_argument("--batch", type=int, default=64,
                        help="Sequences per batch (default 64)")
    parser.add_argument("--seq_len", type=int, default=SEQ_LEN,
                        help="Frames per training sequence (default 200)")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--max_train_files", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")#GPU if available note: cpu hayeb2a batee2 gedan -> train on kaggle if no GPU
    print(f"Device : {device}")
    print(f"Arch   : bilstm  (hidden={args.hidden_dim}, lstm_layers={args.lstm_layers}, "
          f"transformer={'off' if args.no_transformer else f'on, layers={args.transformer_layers}'})")

    # Load data
    print("\nLoading dataset...")
    if args.data_dir:
        X_train, y_train, X_val, y_val = load_numpy_split(args.data_dir)#loading the pre-extracted features
    else:
        X_train, y_train = load_timit_split(args.timit_root, "TRAIN", args.max_train_files)#loading the TIMIT dataset and extracting features on the fly
        X_val, y_val = load_timit_split(args.timit_root, "TEST")

    # Datasets & loaders
    train_ds = SequenceDataset(X_train, y_train, args.seq_len)
    val_ds = SequenceDataset(X_val, y_val, args.seq_len)

    nw = 0  # 0 = main process only; to load in parallel set to the number of workers
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=nw, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=nw, pin_memory=False)

    print(f" Training sequences : {len(train_ds):,}")
    print(f" Val sequences      : {len(val_ds):,}")

    # Class weights
    class_weights = compute_class_weights(y_train).to(device)
    criterion = nn.NLLLoss(weight=class_weights)

    # Build model
    print("\nBuilding model...")
    model = VisemeClassifierBiLSTM(
        hidden_dim = args.hidden_dim,
        num_lstm_layers = args.lstm_layers,
        dropout = args.dropout,
        use_transformer = not args.no_transformer,
        transformer_layers = args.transformer_layers,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {total_params:,}")
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)#Adam optimizer with weight decay for regularization
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    print(f"\nTraining for {args.epochs} epochs...")
    best_acc, best_path = 0.0, args.output

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        loss = train_epoch_seq(model, train_loader, optimizer, criterion, device)
        acc = evaluate_seq(model, val_loader, device)

        scheduler.step()
        elapsed = time.time() - t0

        print(f"  Epoch {epoch:3d}/{args.epochs}  "
              f"loss={loss:.4f}  acc={acc:.4f}  "
              f"lr={scheduler.get_last_lr()[0]:.2e}  ({elapsed:.1f}s)")

        if acc > best_acc:
            best_acc = acc
            torch.save({
                "arch": "bilstm",
                "model_state": model.state_dict(),
                "input_dim": INPUT_DIM,
                "num_visemes": NUM_VISEMES,
                "hidden_dim": args.hidden_dim,
                "num_lstm_layers": args.lstm_layers,
                "use_transformer": not args.no_transformer,
                "transformer_layers": args.transformer_layers,
                "dropout": args.dropout,
                "epoch": epoch,
                "acc": acc,
            }, best_path)
            print(f"New best saved -> {best_path}  (acc={acc:.4f})")

    # Final per-class report
    print(f"\nBest val accuracy: {best_acc:.4f}")
    print("\nPer-class report on validation set:")
    model.eval()
    all_preds, all_true = [], []
    with torch.no_grad():
        for X_b, y_b in val_loader:
            out = model(X_b.to(device))
            preds = out.argmax(dim=-1).reshape(-1).cpu().numpy()
            labels = y_b.reshape(-1).numpy()#reshape to flatten the batch and sequence dimensions into a single dimension for evaluation
            all_preds.extend(preds)
            all_true.extend(labels)

    print(classification_report(all_true, all_preds,
                                 target_names=VISEME_NAMES, zero_division=0))
    print(f"\nDone. Checkpoint: {best_path}")
    print(f"Next step: python export_onnx.py --checkpoint {best_path}")


if __name__ == "__main__":
    main()
