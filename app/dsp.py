"""DSP v2: noise reduction kuat + proteksi bisik + AGC/kompresor/limiter.

Urutan rantai input (16 kHz):
  pre-gain lembut (angkat sinyal kecil supaya RNNoise bisa "mendengar"
  bisik) -> noise reduction (RNNoise, fallback spectral gate) -> AGC
  (target RMS, gain diramp halus) -> kompresor soft-knee + soft limiter.

Kenapa RNNoise, bukan DeepFilterNet: DeepFilterNet butuh PyTorch
(ratusan MB, beban CPU jauh lebih besar) — di Ryzen 5600G tanpa VGA
sambil gaming itu berisiko. RNNoise native sangat ringan (<1% CPU),
dan mode "Kuat" menambahkan spectral gate + expander di atasnya untuk
suara luar (kendaraan, ruangan, orang lain). Jujur: suara orang lain
yang jelas bicara tidak bisa hilang 100% oleh NR mana pun tanpa
mengorbankan suara sendiri; yang bisa dilakukan adalah menekan
sekuat mungkin saat user tidak bicara dan mengurangi sisanya.

pyrnnoise dipakai hanya sebagai penyedia binary librnnoise
(rnnoise.dll / librnnoise.so) lewat ctypes. Modul Python-nya sendiri
menarik audiolab/PyAV (~100 MB) yang tidak kita butuhkan, jadi tidak
pernah di-import; kalau binary tidak ada/gagal dimuat, otomatis
turun ke spectral gate murni tanpa crash.
"""
from __future__ import annotations

import ctypes
import importlib.util
import os

import numpy as np
from scipy.signal import resample_poly, stft, istft

SR = 16000
EPS = 1e-9


def rms_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -120.0
    return float(20.0 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + EPS))


def soft_limit(x: np.ndarray, ceiling: float = 0.95) -> np.ndarray:
    """Soft limiter: linear di bawah knee, tanh di atasnya. Anti clipping."""
    knee = ceiling * 0.7
    ax = np.abs(x)
    over = ax > knee
    if np.any(over):
        y = x.copy()
        y[over] = np.sign(x[over]) * (
            knee + (ceiling - knee) * np.tanh((ax[over] - knee) / (ceiling - knee))
        )
        return y.astype(np.float32)
    return x.astype(np.float32)


def compress(x: np.ndarray, threshold_db: float = -14.0, ratio: float = 3.0,
             knee_db: float = 8.0) -> np.ndarray:
    """Kompresor soft-knee per sampel (stateless, aman untuk chunk)."""
    level_db = 20.0 * np.log10(np.abs(x) + EPS)
    over = level_db - threshold_db
    gain_db = np.zeros_like(level_db)
    above = over > knee_db / 2
    in_knee = (~above) & (over > -knee_db / 2)
    gain_db[above] = -(over[above] - knee_db / 2) * (1.0 - 1.0 / ratio) \
        - (knee_db / 2) * (1.0 - 1.0 / ratio) * 0.5
    gain_db[in_knee] = -((over[in_knee] + knee_db / 2) ** 2 / (2 * knee_db)) \
        * (1.0 - 1.0 / ratio)
    return (x * (10.0 ** (gain_db / 20.0))).astype(np.float32)


class GainSmoother:
    """AGC: gain menuju target RMS, diramp halus antar chunk.

    Gain tidak naik saat sinyal cuma noise/silence (di bawah floor atau
    VAD rendah) supaya jeda antar kata tidak ikut terangkat.
    """

    def __init__(self, target_db: float = -18.0, max_gain_db: float = 24.0,
                 min_gain_db: float = -12.0, floor_db: float = -52.0):
        self.target_db = target_db
        self.max_gain_db = max_gain_db
        self.min_gain_db = min_gain_db
        self.floor_db = floor_db
        self.gain_db = 0.0
        self.last_applied_db = 0.0

    def process(self, x: np.ndarray, speech_prob: float = 1.0,
                force: bool = False) -> np.ndarray:
        level = rms_db(x)
        if force:
            presence = 1.0
        elif level <= self.floor_db:
            presence = 0.0
        else:
            presence = float(np.clip(speech_prob, 0.0, 1.0))
        full = float(np.clip(self.target_db - level,
                             self.min_gain_db, self.max_gain_db))
        idle = min(self.gain_db, 0.0) * 0.7  # jangan angkat silence/jeda
        desired = idle + (presence ** 0.65) * (full - idle)
        # Turun cepat (anti distorsi), naik lebih pelan (anti pumping).
        coeff = 0.70 if desired < self.gain_db else 0.65
        new_gain = self.gain_db + coeff * (desired - self.gain_db)
        ramp_db = np.linspace(self.gain_db, new_gain, len(x), dtype=np.float32)
        self.gain_db = new_gain
        self.last_applied_db = float(new_gain)
        return (x * (10.0 ** (ramp_db / 20.0))).astype(np.float32)


# ---------------------------------------------------------------- RNNoise
class _RNNoiseNative:
    """Wrapper ctypes tipis ke librnnoise (48 kHz, frame 480 sampel)."""

    def __init__(self):
        self.lib = None
        self.state = None
        self._buf48 = np.zeros(0, dtype=np.float32)
        try:
            # Cari binary di: paket pyrnnoise (dev), folder PyInstaller
            # (_MEIPASS, dengan/tanpa subfolder pyrnnoise), samping exe.
            folders = []
            try:
                spec = importlib.util.find_spec("pyrnnoise")
                if spec is not None and spec.submodule_search_locations:
                    folders += list(spec.submodule_search_locations)
            except Exception:
                pass
            import sys
            meipass = getattr(sys, "_MEIPASS", None)
            if meipass:
                folders += [os.path.join(meipass, "pyrnnoise"), meipass]
            exe_dir = os.path.dirname(os.path.abspath(sys.executable))
            folders += [os.path.join(exe_dir, "pyrnnoise"), exe_dir,
                        os.path.join(exe_dir, "_internal", "pyrnnoise"),
                        os.path.join(exe_dir, "_internal")]
            for folder in folders:
                for name in ("rnnoise.dll", "librnnoise.so",
                             "librnnoise.dylib"):
                    path = os.path.join(folder, name)
                    if os.path.exists(path):
                        self.lib = ctypes.CDLL(path)
                        break
                if self.lib is not None:
                    break
            if self.lib is None:
                return
            self.lib.rnnoise_create.restype = ctypes.c_void_p
            self.lib.rnnoise_create.argtypes = [ctypes.c_void_p]
            self.lib.rnnoise_process_frame.restype = ctypes.c_float
            self.lib.rnnoise_process_frame.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
            ]
            self.lib.rnnoise_destroy.argtypes = [ctypes.c_void_p]
            self.state = self.lib.rnnoise_create(None)
            if not self.state:
                self.lib = None
        except Exception:
            self.lib = None
            self.state = None

    @property
    def available(self) -> bool:
        return self.lib is not None and self.state is not None

    def process16k(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        """16 kHz mono float -> (denoised 16 kHz, VAD prob rata-rata)."""
        x48 = resample_poly(x, 3, 1).astype(np.float32)
        self._buf48 = np.concatenate([self._buf48, x48])
        n_frames = len(self._buf48) // 480
        if n_frames == 0:
            return x.copy(), 0.0
        take = self._buf48[: n_frames * 480]
        self._buf48 = self._buf48[n_frames * 480:]
        out = np.zeros_like(take)
        probs = []
        fptr = ctypes.POINTER(ctypes.c_float)
        for i in range(n_frames):
            frame = np.ascontiguousarray(take[i * 480:(i + 1) * 480] * 32768.0)
            dst = np.zeros(480, dtype=np.float32)
            p = self.lib.rnnoise_process_frame(
                self.state, dst.ctypes.data_as(fptr), frame.ctypes.data_as(fptr))
            out[i * 480:(i + 1) * 480] = dst / 32768.0
            probs.append(float(p))
        y = resample_poly(out, 1, 3).astype(np.float32)
        # Samakan panjang persis dengan input chunk.
        if len(y) < len(x):
            y = np.pad(y, (0, len(x) - len(y)))
        return y[:len(x)], float(np.mean(probs)) if probs else 0.0


# ------------------------------------------------------------ Spectral gate
class SpectralGate:
    """Fallback NR + lapisan tambahan mode Kuat.

    Noise PSD dilacak dari frame berenergi rendah (minimum statistics
    sederhana + EMA), gain Wiener-ish dengan floor supaya tidak
    menghasilkan bunyi "musical noise" yang kasar.
    """

    def __init__(self):
        self.noise_psd: np.ndarray | None = None

    def process(self, x: np.ndarray, alpha: float = 1.4,
                floor: float = 0.06) -> tuple[np.ndarray, float]:
        if len(x) < 1024:
            return x.copy(), 0.5
        _, _, z = stft(x, SR, nperseg=512, noverlap=384, boundary="zeros")
        mag = np.abs(z)
        psd = mag ** 2
        # Estimasi noise: persentil rendah per frekuensi dari chunk ini,
        # dicampur dengan ingatan chunk sebelumnya.
        est = np.percentile(psd, 25, axis=1)
        if self.noise_psd is None or self.noise_psd.shape != est.shape:
            self.noise_psd = est
        else:
            # Naik pelan (noise baru), turun lebih cepat (noise hilang).
            up = est > self.noise_psd
            self.noise_psd = np.where(
                up,
                0.85 * self.noise_psd + 0.15 * est,
                0.55 * self.noise_psd + 0.45 * est,
            )
        snr = psd / (self.noise_psd[:, None] + EPS)
        gain = np.maximum(1.0 - alpha / np.maximum(snr, EPS), floor)
        gain = np.minimum(gain, 1.0)
        # Haluskan gain antar frame/frekuensi agar tidak kasar.
        gain = np.apply_along_axis(
            lambda m: np.convolve(m, [0.25, 0.5, 0.25], mode="same"), 1, gain)
        _, y = istft(z * gain, SR, nperseg=512, noverlap=384, boundary=True)
        y = y.astype(np.float32)
        if len(y) < len(x):
            y = np.pad(y, (0, len(x) - len(y)))
        speech = float(np.clip(np.mean(snr > 4.0) * 2.5, 0.0, 1.0))
        return y[:len(x)], speech


def harmonicity(x: np.ndarray) -> float:
    """0..1 kekuatan nada periodik (suara/melodi vs noise acak)."""
    if len(x) < 1024 or rms_db(x) < -58:
        return 0.0
    x = x - np.mean(x)
    spec = np.fft.rfft(x, n=2 * len(x))
    ac = np.fft.irfft(spec * np.conj(spec))[:len(x)]
    if ac[0] <= 0:
        return 0.0
    lo, hi = SR // 400, SR // 50  # lag untuk 50-400 Hz
    peak = np.max(ac[lo:hi]) / ac[0]
    return float(np.clip((peak - 0.25) / 0.55, 0.0, 1.0))


# ------------------------------------------------------------- Bisik detect
def whisper_score(x: np.ndarray) -> float:
    """0..1: seberapa mirip bisik/suara lembut.

    Bisik = level rendah + energi frekuensi tinggi dominan (desis,
    tanpa nada dasar kuat) + zero-crossing tinggi.
    """
    level = rms_db(x)
    if level < -58.0 or level > -14.0 or len(x) < 512:
        return 0.0
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), 1.0 / SR)
    total = spec.sum() + EPS
    hf = spec[(freqs >= 2500) & (freqs <= 7500)].sum() / total
    lf = spec[freqs < 400].sum() / total
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x)))))
    score = 0.0
    score += 0.45 * float(np.clip((hf - 0.18) / 0.35, 0, 1))
    score += 0.25 * float(np.clip((0.16 - lf) / 0.16, 0, 1))
    score += 0.30 * float(np.clip((zcr - 0.08) / 0.22, 0, 1))
    # Makin lembut levelnya, makin mungkin bisik (bukan bicara normal).
    score *= float(np.clip((-16.0 - level) / 14.0, 0.25, 1.0))
    return float(np.clip(score, 0.0, 1.0))


# --------------------------------------------------------------- Rantai input
class InputChain:
    """Pre-gain -> NR (proteksi bisik) -> AGC -> kompresor/limiter.

    mode: "bicara" | "bisik" | "nyanyi"
    nr_level: "mati" | "ringan" | "kuat"  (default kuat: rumah bising)
    """

    def __init__(self, mode: str = "bicara", nr_level: str = "kuat",
                 agc: bool = True):
        self.mode = mode
        self.nr_level = nr_level
        self.agc_enabled = agc
        self.rnnoise = _RNNoiseNative()
        self.gate = SpectralGate()
        self.pre = GainSmoother(target_db=-24.0, max_gain_db=16.0,
                                min_gain_db=-6.0, floor_db=-56.0)
        self.post = GainSmoother(target_db=-18.0, max_gain_db=24.0,
                                 min_gain_db=-12.0, floor_db=-54.0)
        self.backend = "RNNoise" if self.rnnoise.available else "SpectralGate"
        self.info: dict = {}
        self.level_hist: list[float] = []
        self.expand_factor = 1.0

    def configure(self, mode: str, nr_level: str, agc: bool):
        self.mode, self.nr_level, self.agc_enabled = mode, nr_level, agc

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        in_db = rms_db(x)
        w = whisper_score(x)
        if self.mode == "bisik":
            # Proteksi tinggi hanya saat memang ada bisik; saat jeda
            # (w rendah) NR tetap kuat menekan suara luar.
            protect = float(np.clip(w * 1.7, 0.25, 0.9))
        elif self.mode == "nyanyi":
            protect = max(w * 0.7, 0.65)  # melodi bukan speech: NR jangan galak
        else:
            protect = w

        # Presence sebelum NR: bisik terdeteksi, level di atas lantai
        # noise terakhir, atau nada harmonik (suara kecil di ruang
        # sepi). Jeda noise steady tidak diangkat pre-gain.
        if len(self.level_hist) >= 6:
            floor_est = float(np.percentile(self.level_hist, 20))
            level_score = float(np.clip((in_db - floor_est - 3.0) / 6.0, 0, 1))
        else:
            floor_est, level_score = -55.0, 0.6
        harm = harmonicity(x)
        presence_pre = max(min(1.0, w * 1.4), level_score, harm * 0.75)
        if in_db < -34.0 and harm > 0.25:
            # Suara kecil ber-nada di ruang sepi: angkat penuh.
            presence_pre = max(presence_pre, 0.85)
        if self.mode == "nyanyi" and in_db > -42:
            presence_pre = max(presence_pre, 0.8)
        self.level_hist.append(in_db)
        self.level_hist = self.level_hist[-40:]

        # 1) Pre-gain: angkat sinyal kecil SEBELUM NR supaya bisik tidak
        #    dianggap noise. Cap lebih tinggi di mode bisik.
        if self.agc_enabled:
            self.pre.max_gain_db = 22.0 if self.mode == "bisik" else 20.0
            y = self.pre.process(
                x, speech_prob=presence_pre,
                force=(self.mode == "bisik" and w > 0.28 and in_db > -58))
        else:
            y = x.copy()
            self.pre.last_applied_db = 0.0

        # 2) Noise reduction dengan proteksi bisik: makin mirip bisik,
        #    makin banyak sinyal asli (pre-gain) dicampur balik dan
        #    makin tinggi floor gate — bisik tidak dibuang.
        vad = 1.0
        if self.nr_level != "mati":
            dry = y
            if self.rnnoise.available:
                wet, vad = self.rnnoise.process16k(y)
                base_mix = 1.0
                if self.nr_level == "kuat" and protect < 0.5:
                    # Lapisan kedua buat suara luar: spectral gate SANGAT
                    # ringan di atas RNNoise. Alpha besar di sini malah
                    # memakan suara (noise PSD terestimasi dari sinyal
                    # yang sudah bersih). Bisik/nyanyi dilewati.
                    wet, _ = self.gate.process(
                        wet, alpha=0.8, floor=0.10 + 0.20 * protect)
                else:
                    base_mix = 0.72
            else:
                if self.nr_level == "kuat":
                    wet, vad = self.gate.process(
                        y, alpha=2.5, floor=0.03 + 0.16 * protect)
                else:
                    wet, vad = self.gate.process(
                        y, alpha=1.0, floor=0.14 + 0.16 * protect)
                base_mix = 1.0
            mix = base_mix * (1.0 - 0.75 * protect)
            y = (mix * wet + (1.0 - mix) * dry).astype(np.float32)
            # Expander jeda: level chunk cuma setara lantai noise
            # terakhir + bukan bisik + lantai noise memang terdengar
            # (>-36 dB) = jeda, tekan sisa suara luar lebih dalam.
            # Ruang sepi (lantai rendah) tidak kena, jadi suara kecil
            # di ruang sepi aman. Faktor diramp antar chunk anti klik.
            jeda = (level_score < 0.25 and w < 0.28 and floor_est > -36.0
                    and self.mode != "nyanyi")
            target_factor = 0.35 if (self.nr_level == "kuat" and jeda) else 1.0
            ramp = np.linspace(self.expand_factor, target_factor,
                               len(y), dtype=np.float32)
            self.expand_factor = target_factor
            y = (y * ramp).astype(np.float32)

        # 3) AGC akhir + kompresor + limiter.
        if self.agc_enabled:
            # Post-AGC dibatasi: pre-gain yang mengangkat, post hanya
            # kompensasi atenuasi NR. Tanpa cap ini jeda noise ikut naik.
            self.post.max_gain_db = 16.0 if self.mode == "bisik" else 12.0
            presence = max(vad, min(1.0, w * 1.4), harm * 0.75,
                           level_score)
            if self.mode == "nyanyi" and in_db > -42:
                presence = max(presence, 0.75)
            y = self.post.process(
                y, speech_prob=presence,
                force=(self.mode == "bisik" and w > 0.28
                       and rms_db(y) > -56))
            y = compress(y)
        else:
            self.post.last_applied_db = 0.0
        y = soft_limit(y, 0.95)

        self.info = {
            "in_db": in_db, "out_db": rms_db(y), "vad": vad,
            "whisper": w, "protect": protect, "backend": self.backend,
            "gain_db": self.pre.last_applied_db + self.post.last_applied_db,
        }
        return y


class OutputLeveler:
    """Samakan level output konversi (40 kHz) + limiter anti clipping."""

    def __init__(self, target_db: float = -16.0):
        self.agc = GainSmoother(target_db=target_db, max_gain_db=14.0,
                                min_gain_db=-12.0, floor_db=-48.0)

    def process(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return x
        y = self.agc.process(x, speech_prob=1.0)
        return soft_limit(compress(y, threshold_db=-12.0), 0.97)


class Crossfader:
    """Overlap-add 30 ms antar chunk output (ganti fade v1 yang bikin dip)."""

    def __init__(self, fade_samples: int):
        self.fade = fade_samples
        self.tail: np.ndarray | None = None
        t = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
        self.ramp_in = np.sin(t * np.pi / 2) ** 2   # equal-power-ish
        self.ramp_out = np.cos(t * np.pi / 2) ** 2

    def process(self, x: np.ndarray) -> np.ndarray:
        if len(x) <= self.fade:
            return x
        head, body, tail = x[:self.fade], x[self.fade:-self.fade], x[-self.fade:]
        if self.tail is not None:
            head = head * self.ramp_in + self.tail * self.ramp_out
        self.tail = tail.copy()
        return np.concatenate([head, body]).astype(np.float32)
