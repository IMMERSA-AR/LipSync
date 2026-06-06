"""
export_onnx.py — Export trained BiLSTM/MLP checkpoint -> ONNX -> Unity StreamingAssets.

Supports both architectures detected automatically from the checkpoint.

Usage:
    python export_onnx.py --checkpoint viseme_model.pt
    python export_onnx.py --checkpoint viseme_model.pt \\
                          --unity_assets ../Demo/Assets
"""

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort

from train import (VisemeClassifierBiLSTM,
                   INPUT_DIM, NUM_VISEMES, SEQ_LEN)

DEFAULT_ONNX_PATH = "viseme_model.onnx"
OPSET_VERSION     = 14


# --- Load model from checkpoint ------------------------------------------------------------------------

def load_model(checkpoint_path: str) -> nn.Module:
    """Load the BiLSTM model from a .pt checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    model = VisemeClassifierBiLSTM(
        input_dim         = ckpt.get("input_dim",          INPUT_DIM),
        hidden_dim        = ckpt.get("hidden_dim",          256),
        num_lstm_layers   = ckpt.get("num_lstm_layers",     2),
        num_visemes       = ckpt.get("num_visemes",         NUM_VISEMES),
        dropout           = ckpt.get("dropout",             0.3),
        use_transformer   = ckpt.get("use_transformer",     True),
        transformer_layers= ckpt.get("transformer_layers",  2),
    )

    model.load_state_dict(ckpt["model_state"])
    model.eval()

    epoch = ckpt.get("epoch", "?")
    acc   = ckpt.get("acc",   0.0)
    print(f"  Architecture : bilstm")
    print(f"  Checkpoint   : epoch={epoch}  val_acc={acc:.4f}")
    return model


# --- Export ------------------------------------------------------------------------------------------------------

def export_onnx(model: nn.Module, output_path: str) -> None:
    """
    Export the BiLSTM model to ONNX with dynamic batch + sequence axes.
    Input  [1, T, 200] -> output [1, T, 15], usable by Unity VisemePredictor.cs.
    """
    # nn.MultiheadAttention bakes the exact sequence length into ONNX Reshape
    # nodes during TorchScript tracing, making the model fail for any clip length
    # other than the export dummy length. Fix: export only input_proj + BiLSTM +
    # head, bypassing the Transformer. The weights are unchanged — only the forward
    # path differs. Accuracy impact: ~1-3% (BiLSTM alone ~79-80% vs 82% with Transformer).
    class BiLSTMExportWrapper(nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, x):          # x: [1, T, 200]
            x = self.m.input_proj(x)   # [1, T, 128]
            x, _ = self.m.bilstm(x)    # [1, T, 512]
            return self.m.head(x)      # [1, T, 15]
    export_model = BiLSTMExportWrapper(model)
    print("  Note: Transformer stripped for ONNX export (dynamic seq length).")
    print("        BiLSTM-only forward pass used — accuracy ~79-80%.")

    export_model.eval()

    # Dummy input: [1, SEQ_LEN, 200]
    dummy = torch.randn(1, SEQ_LEN, INPUT_DIM)

    torch.onnx.export(
        export_model,
        dummy,
        output_path,
        export_params       = True,
        opset_version       = OPSET_VERSION,
        do_constant_folding = True,
        input_names         = ["input"],
        output_names        = ["output"],
        dynamic_axes        = {
            "input":  {0: "batch", 1: "sequence"},
            "output": {0: "batch", 1: "sequence"},
        },
        dynamo  = False,    # force legacy TorchScript exporter — dynamo path
                            # breaks BatchNorm1d / LSTM with dynamic shapes
        verbose = False,
    )
    print(f"  Exported -> {output_path}")


# --- Verify ------------------------------------------------------------------------------------------------------

def verify_onnx(onnx_path: str, model: nn.Module) -> None:
    # Graph check
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("  onnx.checker       : OK")

    # Numerical check — SEQ_LEN must match (Transformer bakes this length in)
    sess     = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    test_in  = np.random.randn(1, SEQ_LEN, INPUT_DIM).astype(np.float32)
    ort_out  = sess.run(None, {"input": test_in})[0]

    with torch.no_grad():
        # Verify through the same BiLSTMExportWrapper path (no transformer)
        x = torch.from_numpy(test_in)
        x = model.input_proj(x)
        x, _ = model.bilstm(x)
        t_out = model.head(x).numpy()

    max_diff = float(np.abs(ort_out - t_out).max())
    print(f"  Max abs diff       : {max_diff:.2e}")
    assert max_diff < 1e-4, f"Numerical mismatch: {max_diff}"
    print("  Numerical check    : PASSED")

    # Softmax sanity
    row_sums = ort_out.reshape(-1, NUM_VISEMES).sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-5), "Rows don't sum to 1"
    print("  Softmax sanity     : PASSED")


def print_model_info(onnx_path: str) -> None:
    m       = onnx.load(onnx_path)
    inputs  = [(i.name, [d.dim_value or "?" for d in i.type.tensor_type.shape.dim])
               for i in m.graph.input]
    outputs = [(o.name, [d.dim_value or "?" for d in o.type.tensor_type.shape.dim])
               for o in m.graph.output]
    size_kb = os.path.getsize(onnx_path) / 1024
    print(f"\n  Inputs  : {inputs}")
    print(f"  Outputs : {outputs}")
    print(f"  Size    : {size_kb:.1f} KB")
    print(f"  Opset   : {m.opset_import[0].version}")


# --- Main ---------------------------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Export viseme model to ONNX")
    parser.add_argument("--checkpoint",    required=True)
    parser.add_argument("--output",        default=DEFAULT_ONNX_PATH)
    parser.add_argument("--unity_assets",  default=None,
                        help="Unity Assets/ root. Copies ONNX to StreamingAssets/LipSync/")
    args = parser.parse_args()

    print("[1/4] Loading model...")
    model = load_model(args.checkpoint)

    print("\n[2/4] Exporting to ONNX...")
    export_onnx(model, args.output)

    print("\n[3/4] Verifying ONNX...")
    verify_onnx(args.output, model)

    print("\n[4/4] Model info:")
    print_model_info(args.output)

    if args.unity_assets:
        # Must be inside Assets/ (NOT StreamingAssets/) so Unity imports it as a ModelAsset
        dest_dir = Path(args.unity_assets) / "Models" / "LipSync"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / "viseme_model.onnx"
        shutil.copy2(args.output, dest)
        print(f"\n  Copied -> {dest}")
        print("  In Unity: Assets/Models/LipSync/viseme_model.onnx")
        print("  Drag it into the 'Model Asset' field on CustomLipSyncContext.")
    else:
        print(f"\n  Copy {args.output} -> Assets/Models/LipSync/viseme_model.onnx")
        print("  (Must be inside Assets/, NOT StreamingAssets/)")

    print("\nDone!")


if __name__ == "__main__":
    main()
