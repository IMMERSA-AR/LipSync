# LipSync Model — Training Pipeline

Trains a lightweight MLP that maps **39-dim MFCC features → 15 OVR viseme classes**,
exports to ONNX, and places the model into Unity StreamingAssets for runtime inference
via **Unity Sentis**.

---

## Directory layout

```
GP-1/
├--- Demo/                               ← Unity project (untouched by this pipeline)
│   └--- Assets/
│       ├--- Scripts/LipSync/            ← Runtime C# scripts
│       └--- StreamingAssets/LipSync/    ← Place viseme_model.onnx here
│
└--- LipSyncModel/                       ← You are here (kept outside Unity project)
    ├--- phoneme_viseme_map.py
    ├--- train.py
    ├--- export_onnx.py
    ├--- requirements.txt
    └--- README.md
```

Unity runtime scripts live in `Demo/Assets/Scripts/LipSync/`:
```
MFCCExtractor.cs            Pure C# MFCC extraction (mirrors train.py)
VisemePredictor.cs          Unity Sentis inference wrapper
CustomLipSyncContext.cs     Pre-computes timelines; serves visemes during playback
CustomLipSyncMorphTarget.cs Drives Reallusion CC blend shapes
```

---

## Quick-start

### 1. Install Python dependencies

```bash
cd LipSyncModel
pip install -r requirements.txt
```

### 2. Obtain the TIMIT dataset

TIMIT (LDC93S1) is available from the Linguistic Data Consortium:
https://catalog.ldc.upenn.edu/LDC93S1

Expected directory structure:
```
/path/to/TIMIT/
├--- TRAIN/
│   └--- DR1/.../SPEAKER/FILE.WAV + FILE.PHN
└--- TEST/
    └--- DR1/.../SPEAKER/FILE.WAV + FILE.PHN
```

> **No TIMIT license?** See the *Alternative datasets* section below.

### 3. Train the model

```bash
python train.py \
    --timit_root /path/to/TIMIT \
    --epochs 20 \
    --output viseme_model.pt
```

Expected test accuracy: **~65–72 %** viseme-level (consistent with published
MFCC-based phoneme classifiers; lipsync looks smooth even at this level because
adjacent frames are interpolated).

Training time: ~5 min on a modern GPU, ~25 min on CPU.

### 4. Export to ONNX and copy to Unity

```bash
python export_onnx.py \
    --checkpoint viseme_model.pt \
    --unity_assets /path/to/Demo/Assets
```

This exports `viseme_model.onnx`, verifies it numerically, and copies it to
`Assets/StreamingAssets/LipSync/viseme_model.onnx`.

### 5. Wire up in Unity

1. In the Unity Editor, select the **NPC root GameObject** (the one with
   `CustomLipSyncContext`).
2. In the Inspector, drag **`viseme_model.onnx`** (from
   `StreamingAssets/LipSync/`) into the **Model Asset** slot.
3. On `VoiceAPIController`, drag the NPC root into the
   **Custom Lip Sync Context** slot.
4. On `CustomLipSyncMorphTarget`, drag the character's
   `CC_Base_Body` SkinnedMeshRenderer into **Face Mesh**.
5. Press Play — lipsync should fire for every TTS response.

---

## Model architecture

```
Input [B, 195]  ← 5 frames × 39 MFCC features
   │
LinearBlock(195→256, BN, ReLU, Dropout 0.3)
LinearBlock(256→128, BN, ReLU, Dropout 0.3)
LinearBlock(128→64,  BN, ReLU, Dropout 0.3)
   │
Linear(64→15)
Softmax(dim=-1)
   │
Output [B, 15]  ← viseme probability distribution
```

~80 K parameters — estimated inference time on Quest 3: **< 0.3 ms per batch**,
pre-computed for the whole clip before playback begins.

---

## MFCC parameters (must match `MFCCExtractor.cs`)

| Parameter        | Value       |
|-----------------|-------------|
| Sample rate      | 16 000 Hz   |
| Frame length     | 400 samples (25 ms) |
| Hop length       | 160 samples (10 ms) |
| FFT size         | 512         |
| Mel filters      | 26          |
| MFCCs kept       | 13          |
| Delta window     | ±2 frames   |
| Feature dim      | 39 (13+Δ+ΔΔ) |
| Context window   | 5 frames → 195-dim input |
| Mel freq range   | 300–8 000 Hz |
| Pre-emphasis     | 0.97        |

**Do not change these values** without updating the matching constants in
`MFCCExtractor.cs` and `VisemePredictor.cs`.

---

## Alternative datasets (no TIMIT license)

### Mozilla Common Voice + Montreal Forced Aligner

1. Download Common Voice: https://commonvoice.mozilla.org/en/datasets
2. Align phonemes with MFA: https://montreal-forced-aligner.readthedocs.io/
3. Convert MFA TextGrid output → `.phn`-style files.
4. The MFCC extraction code is dataset-agnostic; replace the TIMIT loader with
   your own file reader.

### Synthetic data with eSpeak-NG

```bash
# Install espeak-ng, then:
espeak-ng -v en-us "Hello world" -w hello.wav --ipa
```

Use the IPA output to map to ARPABET, pair with generated audio, and train.
Accuracy will be lower than TIMIT but sufficient for demonstrating the pipeline.

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| Mouth doesn't move | Check that `modelAsset` is assigned in the Inspector |
| Wrong blend shapes | Compare `visemeBlendShapeNames` in `CustomLipSyncMorphTarget` with your CC character's actual blend shape names (use `faceMesh.sharedMesh.GetBlendShapeName(i)` in a debug script) |
| Jittery mouth | Increase `smoothing` on `CustomLipSyncContext` (try 0.7–0.85) |
| Sentis 2.x errors | Replace `IWorker`/`WorkerFactory` calls with `Worker` — see comments marked `--- SENTIS 2.x ---` in `VisemePredictor.cs` |
| Large numerical diff in export | Ensure `model.eval()` is called before export (BatchNorm behaves differently in train mode) |
