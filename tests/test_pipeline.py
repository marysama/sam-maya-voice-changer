"""Test pipeline v2 di Linux pakai audio sintetis (bukan suara user).

Kasus: suara kecil -20 dB, bicara + noise luar, bisik + noise luar,
melodi nyanyi 220-440 Hz vibrato (lonjakan F0 mentah vs smoothing),
konversi penuh model Sam (tidak clipping/crash).

Jalankan: .venv/bin/python tests/test_pipeline.py
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
from scipy.signal import butter, sosfilt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
from dsp import InputChain, OutputLeveler, rms_db  # noqa: E402

SR = 16000
rng = np.random.default_rng(42)


def norm(x, target_db):
    return (x * 10 ** ((target_db - rms_db(x)) / 20)).astype(np.float32)


def speech_like(sec=3.0, f0_base=140.0, syll_rate=3.1):
    """Suara bicara sintetis: harmonik formant bergerak + aspirasi +
    burst konsonan + envelope suku kata (cukup mirip speech asli
    supaya VAD RNNoise bereaksi seperti ke suara manusia)."""
    n = int(sec * SR)
    t = np.arange(n) / SR
    f0 = f0_base + 25 * np.sin(2 * np.pi * 0.7 * t) + 8 * np.sin(2 * np.pi * 2.3 * t)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    x = np.zeros(n)
    F1 = 600 + 250 * np.sin(2 * np.pi * 0.9 * t)
    F2 = 1300 + 500 * np.sin(2 * np.pi * 1.3 * t + 1)
    for k in range(1, 30):
        fk = k * f0_base
        amp = (np.exp(-((fk - F1) / 350) ** 2)
               + 0.7 * np.exp(-((fk - F2) / 450) ** 2)
               + 0.25 * np.exp(-((fk - 2600) / 600) ** 2)) / k ** 0.7
        x += amp * np.sin(k * phase + rng.uniform(0, 6.28))
    syll = (0.25 + 0.75 * (np.sin(2 * np.pi * syll_rate * t) > -0.2)) \
        * (0.7 + 0.3 * np.sin(2 * np.pi * 0.9 * t))
    asp = sosfilt(butter(2, [1500, 6000], btype="band", fs=SR, output="sos"),
                  rng.normal(0, 1, n))
    cons = sosfilt(butter(2, [2500, 7000], btype="band", fs=SR, output="sos"),
                   rng.normal(0, 1, n))
    x = x * syll + 0.18 * asp * syll
    for start in range(0, n - 900, SR // 3):
        x[start:start + 900] += 0.25 * cons[start:start + 900]
    return x.astype(np.float32)


def whisper_like(sec=3.0):
    """Bisik sintetis: noise terfilter formant, tanpa nada dasar."""
    x = rng.normal(0, 1, int(sec * SR))
    y = np.zeros_like(x)
    for lo, hi, g in [(400, 900, 0.5), (1200, 2200, 1.0), (2800, 4500, 0.8),
                      (5000, 7000, 0.4)]:
        sos = butter(2, [lo, hi], btype="band", fs=SR, output="sos")
        y += g * sosfilt(sos, x)
    t = np.arange(len(x)) / SR
    syllable = 0.3 + 0.7 * (np.sin(2 * np.pi * 2.7 * t + 1.0) > -0.1)
    return (y * syllable).astype(np.float32)


def outside_noise(sec=3.0):
    """Noise luar: rumble kendaraan + desis ruangan + babble orang jauh."""
    n = int(sec * SR)
    t = np.arange(n) / SR
    rumble = sosfilt(butter(2, 220, btype="low", fs=SR, output="sos"),
                     rng.normal(0, 1, n)) * (1 + 0.5 * np.sin(2 * np.pi * 0.23 * t))
    hiss = sosfilt(butter(2, [3000, 7000], btype="band", fs=SR, output="sos"),
                   rng.normal(0, 1, n)) * 0.25
    babble_src = speech_like(sec, f0_base=210.0)
    babble = sosfilt(butter(2, [300, 1800], btype="band", fs=SR, output="sos"),
                     babble_src) * 0.45
    return (rumble * 2.2 + hiss + babble).astype(np.float32)


def melody(sec=4.0):
    """Nyanyi lembut: nada 220->262->330->440, vibrato 5.5 Hz."""
    notes = [220.0, 261.6, 329.6, 440.0]
    per = int(sec * SR / len(notes))
    out = []
    for f in notes:
        t = np.arange(per) / SR
        f0 = f * (1 + 0.012 * np.sin(2 * np.pi * 5.5 * t))
        phase = 2 * np.pi * np.cumsum(f0) / SR
        x = sum(np.sin(k * phase) / k for k in range(1, 12))
        env = np.minimum(1, np.minimum(t / 0.05, (per / SR - t) / 0.05))
        out.append(x * env)
    return np.concatenate(out).astype(np.float32)



def laugh_like(sec=3.0):
    """Tawa hahaha: burst 'ha' 130 ms, jeda 90 ms, F0 turun tiap burst."""
    n = int(sec * SR)
    x = np.zeros(n)
    pos = 0
    burst = int(0.13 * SR)
    gap = int(0.09 * SR)
    k = 0
    while pos + burst < n:
        t = np.arange(burst) / SR
        f0 = 320 - 90 * (t / t[-1]) + (k % 3) * 15
        phase = 2 * np.pi * np.cumsum(f0) / SR
        seg = sum(np.sin(m * phase) / m ** 0.8 for m in range(1, 16))
        asp = sosfilt(butter(2, [1200, 5000], btype="band", fs=SR, output="sos"),
                      rng.normal(0, 1, burst))
        env = np.sin(np.pi * t / t[-1]) ** 1.5
        x[pos:pos + burst] = (seg + 0.35 * asp) * env
        pos += burst + gap
        k += 1
    return x.astype(np.float32)


def repetitive_like(sec=3.0):
    """rara riri ruru: suku kata 100 ms berganti formant + trill 24 Hz."""
    vowels = [(730, 1090), (270, 2290), (300, 870), (530, 1840), (570, 840)]
    n = int(sec * SR)
    x = np.zeros(n)
    syl = int(0.10 * SR)
    for i, start in enumerate(range(0, n - syl, syl)):
        f1, f2 = vowels[i % len(vowels)]
        t = np.arange(syl) / SR
        f0 = 165 + 20 * np.sin(2 * np.pi * 3 * t)
        phase = 2 * np.pi * np.cumsum(f0) / SR
        seg = np.zeros(syl)
        for m in range(1, 25):
            amp = (np.exp(-((m * 165 - f1) / 300) ** 2)
                   + 0.7 * np.exp(-((m * 165 - f2) / 400) ** 2)) / m ** 0.7
            seg += amp * np.sin(m * phase)
        trill = 0.55 + 0.45 * np.sin(2 * np.pi * 24 * t)
        env = np.sin(np.pi * t / t[-1]) ** 0.7
        x[start:start + syl] = seg * trill * env
    return x.astype(np.float32)


def hum_like(sec=4.0):
    """Humming mmmmm: nada glide 150->220->175 Hz, lembut->keras->lembut."""
    n = int(sec * SR)
    t = np.arange(n) / SR
    f0 = 150 + 70 * np.sin(2 * np.pi * 0.18 * t) ** 2
    phase = 2 * np.pi * np.cumsum(f0) / SR
    x = sum(np.sin(m * phase) / m ** 1.6 for m in range(1, 8))
    env = 0.25 + 0.75 * np.sin(np.pi * t / sec) ** 2
    return (x * env).astype(np.float32)


def envelope_db(x, sr, hop_ms=25):
    hop = int(sr * hop_ms / 1000)
    frames = [max(rms_db(x[i:i + hop]), -60.0)
              for i in range(0, len(x) - hop, hop)]
    return np.array(frames)


def envelope_corr(e_in, e_out):
    """Korelasi envelope dengan pencarian lag +-10 frame (250 ms)."""
    best = -1.0
    for lag in range(-10, 11):
        a = e_in[max(0, lag):len(e_in) + min(0, lag)]
        b = e_out[max(0, -lag):len(e_out) + min(0, -lag)]
        m = min(len(a), len(b))
        if m > 20:
            best = max(best, float(np.corrcoef(a[:m], b[:m])[0, 1]))
    return best


def modulation_contrast(x, sr):
    """Selisih p90-p10 envelope: makin besar, burst/jeda makin jelas
    (tawa/repetisi tidak jadi bubur rata)."""
    e = envelope_db(x, sr)
    return float(np.percentile(e, 90) - np.percentile(e, 10))

def run_chain(x, mode, nr, chunk_sec=0.5):
    chain = InputChain(mode, nr, agc=True)
    need = int(chunk_sec * SR)
    outs, infos = [], []
    for i in range(0, len(x) - need + 1, need):
        outs.append(chain.process(x[i:i + need]))
        infos.append(dict(chain.info))
    return np.concatenate(outs), infos


def seg_db(x, a, b):
    return rms_db(x[int(a * SR):int(b * SR)])


def main():
    print(f"backend NR: {InputChain().backend}")
    results = {}

    # 1) Suara kecil: bicara di RMS -38 dBFS (20 dB di bawah normal -18)
    quiet = norm(speech_like(3.0), -38.0)
    y, infos = run_chain(quiet, "bicara", "kuat")
    print(f"[kecil]  in {rms_db(quiet):.1f} -> out {rms_db(y):.1f} dBFS, "
          f"peak {np.abs(y).max():.2f}, gain {infos[-1]['gain_db']:+.1f} dB")
    results["quiet_out_db"] = rms_db(y)

    # 2) Bicara normal + noise luar, ada jeda noise-only di awal/akhir
    sp = norm(speech_like(3.0), -20.0)
    nz = norm(outside_noise(5.0), -26.0)
    mix = nz.copy()
    mix[SR:4 * SR] += sp
    y, infos = run_chain(mix, "bicara", "kuat")
    noise_before = seg_db(mix, 0.2, 0.9)
    noise_after = seg_db(y, 0.2, 0.9)
    speech_after = seg_db(y, 1.5, 3.5)
    print(f"[noise]  jeda noise {noise_before:.1f} -> {noise_after:.1f} dBFS "
          f"(turun {noise_before - noise_after:.1f} dB), jeda akhir "
          f"{seg_db(mix, 4.2, 4.9):.1f} -> {seg_db(y, 4.2, 4.9):.1f} dBFS, "
          f"bicara out {speech_after:.1f} dBFS, peak {np.abs(y).max():.2f}")
    results["noise_drop_db"] = noise_before - noise_after

    # 2b) Noise luar non-suara saja (kendaraan + ruangan, tanpa orang)
    nz_only = norm(outside_noise(5.0) - 0.0, -26.0)
    # bangun ulang tanpa babble: rumble+hiss saja
    n5 = 5 * SR
    t5 = np.arange(n5) / SR
    rumble = sosfilt(butter(2, 220, btype="low", fs=SR, output="sos"),
                     rng.normal(0, 1, n5)) * (1 + 0.5 * np.sin(2 * np.pi * 0.23 * t5))
    hiss = sosfilt(butter(2, [3000, 7000], btype="band", fs=SR, output="sos"),
                   rng.normal(0, 1, n5)) * 0.25
    nz_only = norm((rumble * 2.2 + hiss).astype(np.float32), -26.0)
    mix_nz = nz_only.copy()
    mix_nz[SR:4 * SR] += sp
    y, _ = run_chain(mix_nz, "bicara", "kuat")
    print(f"[noise kendaraan/ruangan] jeda {seg_db(mix_nz, 0.2, 0.9):.1f} -> "
          f"{seg_db(y, 0.2, 0.9):.1f} dBFS (turun "
          f"{seg_db(mix_nz, 0.2, 0.9) - seg_db(y, 0.2, 0.9):.1f} dB), "
          f"bicara out {seg_db(y, 1.5, 3.5):.1f} dBFS")

    # 3) Bisik + noise luar bersamaan (kasus utama user)
    wh = norm(whisper_like(3.0), -36.0)
    nz2 = norm(outside_noise(5.0), -34.0)
    mix2 = nz2.copy()
    mix2[SR:4 * SR] += wh
    for mode, nr in [("bisik", "kuat"), ("bicara", "kuat"), ("bisik", "mati")]:
        y, infos = run_chain(mix2, mode, nr)
        print(f"[bisik/{mode}/NR-{nr}] jeda awal {seg_db(mix2, 0.2, 0.9):.1f} -> "
              f"{seg_db(y, 0.2, 0.9):.1f}, jeda akhir "
              f"{seg_db(mix2, 4.2, 4.9):.1f} -> {seg_db(y, 4.2, 4.9):.1f} dBFS, "
              f"bisik out "
              f"{seg_db(y, 1.5, 3.5):.1f} dBFS, peak {np.abs(y).max():.2f}, "
              f"whisper_score {np.mean([i['whisper'] for i in infos[2:8]]):.2f}, "
              f"gain {infos[-1]['gain_db']:+.1f} dB")
        if mode == "bisik" and nr == "kuat":
            results["whisper_out_db"] = seg_db(y, 1.5, 3.5)
            results["whisper_noise_drop"] = seg_db(mix2, 0.2, 0.9) - seg_db(y, 0.2, 0.9)

    # 4) Fallback spectral gate (paksa RNNoise mati)
    chain = InputChain("bicara", "kuat", agc=True)
    chain.rnnoise.lib = None
    chain.rnnoise.state = None
    chain.backend = "SpectralGate"
    need = int(0.5 * SR)
    outs = [chain.process(mix[i:i + need]) for i in range(0, len(mix) - need + 1, need)]
    y = np.concatenate(outs)
    print(f"[fallback spectral] jeda noise {seg_db(mix, 0.2, 0.9):.1f} -> "
          f"{seg_db(y, 0.2, 0.9):.1f} dBFS, bicara out {seg_db(y, 1.5, 3.5):.1f}, "
          f"peak {np.abs(y).max():.2f}")

    # 5) Melodi nyanyi + F0 smoothing + konversi penuh model Sam
    from engine import VoiceEngine, smooth_f0
    models = os.path.join(os.path.dirname(__file__), "..", "models-test")
    engine = VoiceEngine(models)
    mel = norm(melody(4.0), -24.0)
    clean, _ = run_chain(mel, "nyanyi", "kuat", chunk_sec=0.8)
    print(f"[nyanyi] in {rms_db(mel):.1f} -> chain out {rms_db(clean):.1f} dBFS")

    def max_jump(f0):
        v = f0[f0 > 0]
        return float(np.max(np.abs(np.diff(12 * np.log2(v[1:] / v[:-1]))))) \
            if len(v) > 1 else 0.0

    leveler = OutputLeveler()
    t0 = time.perf_counter()
    out = engine.convert(clean[:int(2.0 * SR)], "Sam", 1, sing=True)
    dt = (time.perf_counter() - t0) * 1000
    raw, sm = engine.last_f0_raw, engine.last_f0_smooth
    print(f"[F0]     lonjakan maks mentah {max_jump(raw):.1f} semitone/frame -> "
          f"smoothing {max_jump(sm):.1f}; voiced {np.mean(raw > 0) * 100:.0f}%")
    out = leveler.process(out)
    print(f"[convert Sam] 2.0 dtk audio -> {len(out) / 40000:.2f} dtk @40k, "
          f"RMS {rms_db(out):.1f} dBFS, peak {np.abs(out).max():.2f}, "
          f"waktu {dt:.0f} ms ({engine.provider_used})")

    # Injeksi lonjakan oktaf buatan ke F0 bersih: smoothing harus membetulkan
    f0_test = np.full(200, 220.0, dtype=np.float32)
    f0_test[50:55] *= 2.0
    f0_test[120:124] *= 0.5
    fixed = smooth_f0(f0_test, sing=True)
    print(f"[F0 oktaf buatan] maks deviasi setelah koreksi: "
          f"{np.max(np.abs(12 * np.log2(fixed / 220.0))):.2f} semitone")

    # 6) Tawa / repetitif / bicara cepat / hum: pipeline penuh
    #    chain -> konteks -> convert Sam -> crossfade, chunk 0.3 vs 0.5
    from dsp import Crossfader
    cases = [
        ("tawa hahaha", norm(laugh_like(3.0), -20.0), "bicara"),
        ("repetitif rara-riri", norm(repetitive_like(3.0), -20.0), "bicara"),
        ("bicara cepat", norm(speech_like(3.0, syll_rate=6.5), -20.0), "bicara"),
        ("hum mmmmm", norm(hum_like(4.0), -22.0), "nyanyi"),
    ]
    for name, sig, mode in cases:
        for chunk_sec in (0.3, 0.5):
            chain = InputChain(mode, "kuat", agc=True)
            ctx = 0.5 if mode == "nyanyi" else 0.35
            need = int(chunk_sec * SR)
            history = np.zeros(int(0.5 * SR), dtype=np.float32)
            xf = Crossfader(int(0.030 * 40000))
            outs = []
            for i in range(0, len(sig) - need + 1, need):
                clean = chain.process(sig[i:i + need])
                window = np.concatenate([history[-int(ctx * SR):], clean])
                history = np.concatenate([history, clean])[-int(0.5 * SR):]
                o = engine.convert(window, "Sam", 1, sing=(mode == "nyanyi"))
                outs.append(xf.process(o[int(ctx * 40000):]))
            y = np.concatenate(outs)
            corr = envelope_corr(envelope_db(sig, SR),
                                 envelope_db(y, 40000))
            print(f"[{name} chunk {chunk_sec}] kontras envelope in "
                  f"{modulation_contrast(sig, SR):.1f} dB -> out "
                  f"{modulation_contrast(y, 40000):.1f} dB, korelasi "
                  f"envelope {corr:.2f}, RMS out {rms_db(y):.1f} dBFS, "
                  f"peak {np.abs(y).max():.2f}")

    # 7) Hum: F0 tidak putus, level tidak drop-out oleh gate/NR
    hum = norm(hum_like(4.0), -26.0)
    clean, infos = run_chain(hum, "nyanyi", "kuat", chunk_sec=0.5)
    e = envelope_db(clean, SR, hop_ms=100)
    engine.convert(clean[:2 * SR], "Sam", 1, sing=True)
    print(f"[hum lembut] chain RMS {rms_db(clean):.1f} dBFS, envelope "
          f"100ms min {e.min():.1f} / median {np.median(e):.1f} dB, "
          f"F0 voiced {np.mean(engine.last_f0_raw > 0) * 100:.0f}% -> "
          f"smoothing {np.mean(engine.last_f0_smooth > 0) * 100:.0f}%, "
          f"lonjakan maks {max_jump(engine.last_f0_smooth):.1f} semitone")

    assert np.abs(out).max() <= 0.98, "clipping!"
    print("\nSEMUA TEST SELESAI TANPA CRASH/CLIPPING")
    print(results)


if __name__ == "__main__":
    main()
