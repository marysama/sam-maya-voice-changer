"""Mesin konversi suara Sam/Maya: ContentVec + RMVPE + RVC ONNX.

Pipeline (RVC v2, model hasil export Applio):
  audio 16 kHz mono -> ContentVec (768-dim, 50 frame/detik, di-repeat x2 = 100 fps)
                    -> RMVPE (F0 per 10 ms = 100 fps)
                    -> model RVC ONNX (phone, phone_lengths, sid, rate, pitch, nsff0)
                    -> audio 40 kHz mono

Tanpa .index (FAISS): retrieval dimatikan, kualitas sedikit di bawah
dengan index tapi jauh lebih ringan dan stabil. Index Sam/Maya 147/167 MB
dan faiss-cpu bikin paket bengkak + rawan crash di Windows.
"""
from __future__ import annotations

import os
import time

import numpy as np
import onnxruntime as ort

SR_IN = 16000
SR_OUT = 40000
HOP = 160  # sampel per frame F0 di 16 kHz (10 ms)


def pick_providers() -> list[str]:
    """DirectML kalau ada (AMD 5600G), fallback CPU. Tidak pernah crash
    hanya karena DirectML gagal: sesi dibuat ulang dengan CPU saja."""
    avail = ort.get_available_providers()
    providers = []
    if "DmlExecutionProvider" in avail:
        providers.append("DmlExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


def make_session(path: str, providers: list[str]) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = max(2, (os.cpu_count() or 4) // 2)
    try:
        return ort.InferenceSession(path, sess_options=opts, providers=providers)
    except Exception:
        # DirectML gagal (driver/DLL): jangan mati, turun ke CPU.
        return ort.InferenceSession(
            path, sess_options=opts, providers=["CPUExecutionProvider"]
        )


def smooth_f0(f0: np.ndarray, sing: bool = False) -> np.ndarray:
    """Haluskan F0 + koreksi lonjakan oktaf, tanpa mem-flatten melodi
    dan tanpa menghaluskan tawa/repetisi cepat jadi bubur.

    Diproses per run voiced terpisah: jeda unvoiced antar "ha-ha-ha"
    atau suku kata cepat adalah batas keras, smoothing tidak menyeberang.
    Run pendek (<5 frame, interjeksi) dibiarkan apa adanya.
    - Koreksi oktaf: frame ~2x/~0.5x median lokal digeser balik.
    - Median pendek + EMA log ringan: vibrato tetap lewat.
    """
    f0 = np.asarray(f0, dtype=np.float64).copy()
    voiced = f0 > 0
    if voiced.sum() < 5:
        return f0.astype(np.float32)
    result = f0.copy()

    def median_filter(x: np.ndarray, k: int) -> np.ndarray:
        if len(x) < k:
            return x.copy()
        pad = k // 2
        xp = np.pad(x, pad, mode="edge")
        return np.array([np.median(xp[i:i + k]) for i in range(len(x))])

    # Pisahkan run voiced yang dipisah unvoiced >= 2 frame (20 ms).
    runs = []
    start = None
    gap = 0
    for i, v in enumerate(voiced):
        if v:
            if start is None:
                start = i
            gap = 0
        elif start is not None:
            gap += 1
            if gap >= 2:
                runs.append((start, i - gap + 1))
                start = None
                gap = 0
    if start is not None:
        runs.append((start, len(f0)))

    for a, b in runs:
        seg = f0[a:b].copy()
        mask = seg > 0
        if mask.sum() < 5:
            continue  # interjeksi pendek: jangan diutak-atik
        idx = np.arange(len(seg))
        filled = seg.copy()
        filled[~mask] = np.interp(idx[~mask], idx[mask], seg[mask])
        local_med = median_filter(filled, 15)
        ratio = filled / np.maximum(local_med, 1.0)
        filled = np.where((ratio > 1.7) & (ratio < 2.35), filled / 2.0, filled)
        filled = np.where((ratio > 0.42) & (ratio < 0.59), filled * 2.0, filled)
        filled = median_filter(filled, 5 if sing else 3)
        alpha = 0.45 if sing else 0.6
        logf = np.log(np.maximum(filled, 1.0))
        out = np.empty_like(logf)
        acc = logf[0]
        for i, v in enumerate(logf):
            # Lompatan nada asli/tawa tidak ditahan.
            aa = alpha if abs(v - acc) < 0.35 else 0.9
            acc = acc + aa * (v - acc)
            out[i] = acc
        seg_out = np.exp(out)
        seg_out[~mask] = 0.0
        result[a:b] = seg_out
    result[~voiced] = 0.0
    return result.astype(np.float32)


def coarse_pitch(f0: np.ndarray) -> np.ndarray:
    """F0 Hz -> bin mel 1..255 (rentang 50..1100 Hz), standar RVC."""
    f0_min, f0_max = 50.0, 1100.0
    mel_min = 1127.0 * np.log(1.0 + f0_min / 700.0)
    mel_max = 1127.0 * np.log(1.0 + f0_max / 700.0)
    mel = 1127.0 * np.log(1.0 + np.maximum(f0, 0.0) / 700.0)
    voiced = mel > 0
    mel[voiced] = (mel[voiced] - mel_min) * 254.0 / (mel_max - mel_min) + 1.0
    mel = np.clip(mel, 1.0, 255.0)
    return np.rint(mel).astype(np.int64)


class VoiceEngine:
    def __init__(self, models_dir: str):
        self.models_dir = models_dir
        self.providers = pick_providers()
        self.vec = make_session(
            os.path.join(models_dir, "vec-768-layer-12.onnx"), self.providers
        )
        self.rmvpe = make_session(
            os.path.join(models_dir, "rmvpe.onnx"), self.providers
        )
        self._voice_sessions: dict[str, ort.InferenceSession] = {}
        self.provider_used = self.vec.get_providers()[0]
        self.last_convert_ms = 0.0
        self.last_f0_raw = None
        self.last_f0_smooth = None

    def _voice(self, name: str) -> ort.InferenceSession:
        if name not in self._voice_sessions:
            path = os.path.join(self.models_dir, f"{name}.onnx")
            self._voice_sessions[name] = make_session(path, self.providers)
        return self._voice_sessions[name]

    def available_voices(self) -> list[str]:
        out = []
        for name in ("Sam", "Maya"):
            if os.path.exists(os.path.join(self.models_dir, f"{name}.onnx")):
                out.append(name)
        return out

    def convert(
        self, audio16k: np.ndarray, voice: str, pitch_semitones: float,
        sing: bool = False,
    ) -> np.ndarray:
        """audio16k float32 mono -> audio 40 kHz float32 mono."""
        t0 = time.perf_counter()
        audio = np.asarray(audio16k, dtype=np.float32).reshape(-1)
        peak = np.abs(audio).max() if audio.size else 0.0
        if peak > 0.95:
            audio = audio / (peak / 0.95)

        # ContentVec: (1,1,T) -> embed (1,768,frames) atau (1,frames,768)
        vec_in = self.vec.get_inputs()[0].name
        embed = self.vec.run(
            None, {vec_in: audio.reshape(1, 1, -1).astype(np.float32)}
        )[0]
        if embed.shape[1] == 768:
            feats = np.transpose(embed, (0, 2, 1))  # (1, frames, 768)
        else:
            feats = embed
        # 50 fps -> 100 fps menyamai F0
        feats = np.repeat(feats, 2, axis=1).astype(np.float32)

        # RMVPE versi MoeSS: waveform + threshold -> f0, uv
        rmvpe_inputs = {i.name: i for i in self.rmvpe.get_inputs()}
        feed = {}
        for name in rmvpe_inputs:
            if name == "threshold":
                feed[name] = np.array(0.03, dtype=np.float32)
            else:
                feed[name] = audio.reshape(1, -1).astype(np.float32)
        f0 = self.rmvpe.run(None, feed)[0].reshape(-1).astype(np.float32)

        frames = min(feats.shape[1], f0.shape[0], max(1, len(audio) // HOP))
        feats = feats[:, :frames, :]
        self.last_f0_raw = f0[:frames].copy()
        f0 = smooth_f0(f0[:frames], sing=sing)
        self.last_f0_smooth = f0.copy()
        f0 = f0 * float(2.0 ** (pitch_semitones / 12.0))
        pitch = coarse_pitch(f0.copy())

        session = self._voice(voice)
        values = {
            "phone": feats,
            "phone_lengths": np.array([frames], dtype=np.int64),
            "sid": np.array([0], dtype=np.int64),
            "ds": np.array([0], dtype=np.int64),
            "rate": np.array([1.0], dtype=np.float32),
            "pitch": pitch.reshape(1, -1),
            "nsff0": f0.reshape(1, -1).astype(np.float32),
            "pitchf": f0.reshape(1, -1).astype(np.float32),
            "rnd": np.random.randn(1, 192, frames).astype(np.float32),
        }
        feed = {}
        for inp in session.get_inputs():
            if inp.name in values:
                arr = values[inp.name]
                if inp.type == "tensor(float16)":
                    arr = arr.astype(np.float16)
                feed[inp.name] = arr
        out = session.run(None, feed)[0].reshape(-1).astype(np.float32)
        out = np.clip(out, -1.0, 1.0)
        self.last_convert_ms = (time.perf_counter() - t0) * 1000.0
        return out
