from pathlib import Path
import shutil
import wave
import numpy as np
from scipy.signal import fftconvolve


REPO_ROOT = Path(__file__).resolve().parents[1]
BRIR_SRC = REPO_ROOT / "benchmarks" / "results" / "spatial_rir" / "waverattle_personalized_brir.wav"
AUDIO_DIR = REPO_ROOT / "site" / "audio"


def read_wav_f32(path: Path) -> tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width: {sw}")
    return sr, data.reshape(-1, nch)


def write_wav_pcm16(path: Path, sr: int, data: np.ndarray) -> None:
    clipped = np.clip(data, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    nch = 1 if pcm.ndim == 1 else pcm.shape[1]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(nch)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def synth_dry_phrase(sr: int, duration_s: float = 4.0) -> np.ndarray:
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float64) / sr
    sig = np.zeros(n, dtype=np.float64)

    # Plucked acoustic arpeggio (D minor 9 feel) so binaural space & tail shine cleanly
    notes = [
        (0.08, 293.66, 0.55),
        (0.42, 349.23, 0.45),
        (0.76, 440.00, 0.50),
        (1.10, 523.25, 0.48),
        (1.48, 659.25, 0.44),
        (1.92, 440.00, 0.42),
        (2.35, 349.23, 0.40),
    ]
    for onset, freq, amp in notes:
        mask = t >= onset
        lt = t[mask] - onset
        env = (1.0 - np.exp(-lt / 0.004)) * np.exp(-lt / 0.42)
        tone = (
            0.70 * np.sin(2.0 * np.pi * freq * lt)
            + 0.22 * np.sin(2.0 * np.pi * 2.0 * freq * lt) * np.exp(-lt / 0.25)
            + 0.10 * np.sin(2.0 * np.pi * 3.0 * freq * lt) * np.exp(-lt / 0.16)
        )
        sig[mask] += amp * env * tone

    # Subtle crisp woodblock clicks to reveal early reflections & ITD/ILD
    for onset in [2.85, 3.08, 3.31]:
        mask = (t >= onset) & (t < onset + 0.06)
        lt = t[mask] - onset
        click = 0.55 * np.exp(-lt / 0.011) * (
            np.sin(2.0 * np.pi * 1120.0 * lt) + 0.5 * np.sin(2.0 * np.pi * 2380.0 * lt)
        )
        sig[mask] += click

    peak = float(np.max(np.abs(sig))) + 1e-12
    sig = sig / peak * (10.0 ** (-3.0 / 20.0))
    return sig.astype(np.float32)


def main() -> None:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    sr, brir = read_wav_f32(BRIR_SRC)
    dry = synth_dry_phrase(sr, duration_s=4.0)

    wet_l = fftconvolve(dry, brir[:, 0], mode="full")
    wet_r = fftconvolve(dry, brir[:, 1], mode="full")
    wet = np.stack([wet_l, wet_r], axis=1)
    # Trim trailing near-silence beyond 4.6 s while keeping smooth decay tail
    max_len = min(len(wet), int(sr * 4.6))
    wet = wet[:max_len]
    fade = np.linspace(1.0, 0.0, int(sr * 0.12), dtype=np.float64)[:, None]
    wet[-len(fade):] *= fade

    wet_peak = float(np.max(np.abs(wet))) + 1e-12
    wet = (wet / wet_peak * (10.0 ** (-2.0 / 20.0))).astype(np.float32)

    dry_stereo = np.stack([dry, dry], axis=1)
    write_wav_pcm16(AUDIO_DIR / "dry_signal.wav", sr, dry_stereo)
    write_wav_pcm16(AUDIO_DIR / "waverattle_personalized_brir_demo.wav", sr, wet)
    shutil.copy2(BRIR_SRC, AUDIO_DIR / "brir_impulse.wav")

    print(f"Generated demo audio @ {sr} Hz in {AUDIO_DIR}")
    print(f"  dry_signal.wav: {len(dry) / sr:.2f}s peak={np.max(np.abs(dry)):.3f}")
    print(f"  waverattle_personalized_brir_demo.wav: {len(wet) / sr:.2f}s peak={np.max(np.abs(wet)):.3f}")
    print(f"  brir_impulse.wav: {len(brir) / sr:.2f}s peak={np.max(np.abs(brir)):.3f}")


if __name__ == "__main__":
    main()
