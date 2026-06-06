import numpy as np
import librosa

# MFCC parameters - MUST match the MFCCExtractor.cs in unity to prevent any mismatch
# These parameters came from unity
TARGET_SR = 16000
FRAME_LEN = 400       # 25 ms
HOP_LEN = 160         # 10 ms
FFT_SIZE = 512
NUM_MEL = 26
NUM_MFCC = 13
DELTA_WIN = 2
FEATURE_DIM = NUM_MFCC * 3 + 1   # 40
CONTEXT_FRAMES = 5
INPUT_DIM = FEATURE_DIM * CONTEXT_FRAMES   # 200
PRE_EMPHASIS = 0.97
MEL_FMIN = 300.0
MEL_FMAX = 8000.0


def _hamming(n):
    return 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(n) / (n - 1)) #Used for hamming window

#conversion functions
def _hz_to_mel(hz):  return 2595.0 * np.log10(1.0 + hz / 700.0)
def _mel_to_hz(mel): return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

def _mel_filterbank(num_filters, fft_size, sr, fmin, fmax):
    'Build triangle mel filterbank to combine FFT bins into mel frequency ones'
    bins = fft_size // 2 + 1
    mel_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), num_filters + 2)
    hz_pts = _mel_to_hz(mel_pts)
    bin_idx = np.floor((fft_size + 1) * hz_pts / sr).astype(int)
    bank = np.zeros((num_filters, bins), dtype=np.float32)
    for m in range(1, num_filters + 1):
        lo, ctr, hi = bin_idx[m-1], bin_idx[m], bin_idx[m+1]
        for b in range(lo, ctr):
            if b < bins: bank[m-1, b] = (b - lo + 1e-6) / (ctr - lo + 1e-6)
        for b in range(ctr, hi+1):
            if b < bins: bank[m-1, b] = (hi - b + 1e-6) / (hi - ctr + 1e-6)
    return bank

def _dct_matrix(num_ceps, num_filters):
    'Dc matrix compresses 26 bands into 13 cepstral coefficients'
    d = np.zeros((num_ceps, num_filters), dtype=np.float32)
    for c in range(num_ceps):
        norm = np.sqrt(1.0 / num_filters) if c == 0 else np.sqrt(2.0 / num_filters)
        for m in range(num_filters):
            d[c, m] = norm * np.cos(np.pi * c * (2*m + 1) / (2.0 * num_filters))
    return d

_HAMMING = _hamming(FRAME_LEN)
_MEL_BANK = _mel_filterbank(NUM_MEL, FFT_SIZE, TARGET_SR, MEL_FMIN, MEL_FMAX)
_DCT = _dct_matrix(NUM_MFCC, NUM_MEL)

def _delta(x, win):
    'Calculate how Features change over time with window win on each side'
    T = x.shape[0]
    denom = 2.0 * sum(n*n for n in range(1, win+1))#Normalization factor for the delta calculation
    d = np.zeros_like(x)
    for n in range(1, win+1):
        ahead = np.minimum(np.arange(T) + n, T-1)
        behind = np.maximum(np.arange(T) - n, 0)
        d += n * (x[ahead] - x[behind])
    return d / denom

def extract_mfcc(samples, source_sr):
    'Main logic of extraing the mfcc features from audio samplles. 40 features per frame: 13 MFCC + 13 delta + 13 delta-delta + 1 log energy'
    if source_sr != TARGET_SR:
        samples = librosa.resample(samples, orig_sr=source_sr, target_sr=TARGET_SR)
    emp = np.concatenate([[samples[0]], samples[1:] - PRE_EMPHASIS * samples[:-1]])
    num_frames = max(1, 1 + (len(emp) - FRAME_LEN) // HOP_LEN)
    mfcc_frames = np.zeros((num_frames, NUM_MFCC), dtype=np.float32)
    log_energy_frames = np.zeros(num_frames, dtype=np.float32)
    for fi in range(num_frames):
        start = fi * HOP_LEN
        frame = np.zeros(FFT_SIZE, dtype=np.float64)
        copy_len = min(FRAME_LEN, len(emp) - start)
        frame_samples = emp[start:start+copy_len]
        frame[:copy_len] = frame_samples * _HAMMING[:copy_len]
        # Log RMS energy of the raw (unwindowed) pre-emphasised frame
        rms = np.sqrt(np.mean(frame_samples ** 2) + 1e-10)
        log_energy_frames[fi] = float(np.log(rms))

        spectrum = np.fft.rfft(frame, n=FFT_SIZE)
        power = (spectrum.real**2 + spectrum.imag**2).astype(np.float32)
        mel_energy = _MEL_BANK @ power # Mel filterbank combines FFT bins into mel frequency bands
        mfcc_frames[fi] = _DCT @ np.log(mel_energy + 1e-10)
    d1 = _delta(mfcc_frames, DELTA_WIN)
    d2 = _delta(d1, DELTA_WIN)
    features_39 = np.concatenate([mfcc_frames, d1, d2], axis=1)
    return np.concatenate([features_39, log_energy_frames[:, None]], axis=1)  # added log energy as 40th feature

def build_context(frames):
    """To take features from CONTEXT_FRAMES frames around the current frame and concatenate them into a big vector.
        For the model to see the context"""
    T, half = frames.shape[0], CONTEXT_FRAMES // 2
    out = np.zeros((T, INPUT_DIM), dtype=np.float32)
    for t in range(T):
        for c, offset in enumerate(range(-half, half+1)):
            src = max(0, min(T-1, t+offset))
            out[t, c*FEATURE_DIM:(c+1)*FEATURE_DIM] = frames[src]
    return out
