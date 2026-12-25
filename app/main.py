"""Sam/Maya Voice Changer — aplikasi desktop Windows, tanpa browser.

Pilih mic, pilih output (CABLE Input buat virtual mic, atau headphone
buat monitor), pilih suara Sam/Maya, Start. Selesai.
"""
from __future__ import annotations

import os
import queue
import sys
import threading
import tkinter as tk
import urllib.request
from math import gcd
from tkinter import messagebox, ttk

import numpy as np

SUPPORT_FILES = {
    "vec-768-layer-12.onnx": (
        "https://huggingface.co/NaruseMioShirakana/MoeSS-SUBModel/"
        "resolve/main/vec-768-layer-12.onnx"
    ),
    "rmvpe.onnx": (
        "https://huggingface.co/NaruseMioShirakana/MoeSS-SUBModel/"
        "resolve/main/RMVPE.onnx"
    ),
}
PITCH_PRESET = {"Sam": 1, "Maya": 6}
CONTEXT_SEC = 0.25


def base_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def models_dir() -> str:
    env = os.environ.get("SAM_MAYA_MODELS")
    if env:
        return env
    return os.path.join(base_dir(), "models")


class Streamer:
    """Mic -> chunk -> konversi -> output. Semua di thread terpisah."""

    def __init__(self, engine, in_dev, out_dev, voice, pitch, chunk_sec,
                 level_cb, status_cb):
        import sounddevice as sd

        self.sd = sd
        self.engine = engine
        self.voice = voice
        self.pitch = pitch
        self.chunk_sec = chunk_sec
        self.level_cb = level_cb
        self.status_cb = status_cb
        self.in_dev = in_dev
        self.out_dev = out_dev
        self.running = False
        self.in_q: queue.Queue[np.ndarray] = queue.Queue()
        self.out_buf = np.zeros(0, dtype=np.float32)
        self.out_lock = threading.Lock()
        self.underruns = 0
        out_info = sd.query_devices(out_dev, "output")
        self.out_sr = int(out_info["default_samplerate"])
        g = gcd(40000, self.out_sr)
        self.up, self.down = self.out_sr // g, 40000 // g

    def _in_cb(self, indata, frames, time_info, status):
        x = indata[:, 0].astype(np.float32).copy()
        self.level_cb(float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0)
        self.in_q.put(x)

    def _out_cb(self, outdata, frames, time_info, status):
        with self.out_lock:
            if len(self.out_buf) >= frames:
                chunk = self.out_buf[:frames]
                self.out_buf = self.out_buf[frames:]
            else:
                chunk = np.zeros(frames, dtype=np.float32)
                if len(self.out_buf):
                    chunk[: len(self.out_buf)] = self.out_buf
                    self.out_buf = np.zeros(0, dtype=np.float32)
                self.underruns += 1
        outdata[:, 0] = chunk
        if outdata.shape[1] > 1:
            outdata[:, 1] = chunk

    def start(self):
        self.running = True
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()
        self.in_stream = self.sd.InputStream(
            device=self.in_dev, samplerate=16000, channels=1,
            dtype="float32", blocksize=1600, callback=self._in_cb,
        )
        self.out_stream = self.sd.OutputStream(
            device=self.out_dev, samplerate=self.out_sr, channels=2,
            dtype="float32", blocksize=1024, callback=self._out_cb,
        )
        self.in_stream.start()
        self.out_stream.start()

    def stop(self):
        self.running = False
        for s in (getattr(self, "in_stream", None),
                  getattr(self, "out_stream", None)):
            if s is not None:
                try:
                    s.stop(); s.close()
                except Exception:
                    pass

    def _work(self):
        from scipy.signal import resample_poly

        need = int(self.chunk_sec * 16000)
        ctx_len = int(CONTEXT_SEC * 16000)
        buf = np.zeros(0, dtype=np.float32)
        context = np.zeros(ctx_len, dtype=np.float32)
        fade = int(0.008 * 40000)
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        while self.running:
            try:
                buf = np.concatenate([buf, self.in_q.get(timeout=0.2)])
            except queue.Empty:
                continue
            while len(buf) >= need and self.running:
                chunk, buf = buf[:need], buf[need:]
                window = np.concatenate([context, chunk])
                context = chunk[-ctx_len:]
                try:
                    out = self.engine.convert(window, self.voice, self.pitch)
                except Exception as exc:  # jangan mati di tengah jalan
                    self.status_cb(f"Error konversi: {exc}")
                    continue
                out = out[int(CONTEXT_SEC * 40000):]
                if len(out) > 2 * fade:
                    out[:fade] *= ramp
                    out[-fade:] *= ramp[::-1]
                if self.out_sr != 40000:
                    out = resample_poly(out, self.up, self.down).astype(
                        np.float32)
                with self.out_lock:
                    # jaga buffer tidak menumpuk > 1,5 detik (latency liar)
                    if len(self.out_buf) > int(1.5 * self.out_sr):
                        self.out_buf = self.out_buf[-int(0.5 * self.out_sr):]
                    self.out_buf = np.concatenate([self.out_buf, out])
                    buf_ms = len(self.out_buf) / self.out_sr * 1000
                self.status_cb(
                    f"{self.engine.provider_used} | konversi "
                    f"{self.engine.last_convert_ms:.0f} ms | buffer "
                    f"{buf_ms:.0f} ms | underrun {self.underruns}")


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Sam/Maya Voice Changer")
        self.geometry("460x430")
        self.resizable(False, False)
        self.engine = None
        self.streamer = None
        self.level = 0.0
        self._build()
        self.after(60, self._poll)
        threading.Thread(target=self._load_engine, daemon=True).start()

    def _build(self):
        import sounddevice as sd

        pad = {"padx": 12, "pady": 4}
        ttk.Label(self, text="Sam / Maya Voice Changer",
                  font=("Segoe UI", 15, "bold")).pack(pady=(12, 2))
        self.status = ttk.Label(self, text="Menyiapkan model...")
        self.status.pack()

        devices = sd.query_devices()
        self.inputs = [(i, d["name"]) for i, d in enumerate(devices)
                       if d["max_input_channels"] > 0]
        self.outputs = [(i, d["name"]) for i, d in enumerate(devices)
                        if d["max_output_channels"] > 0]

        ttk.Label(self, text="Microphone:").pack(anchor="w", **pad)
        self.in_box = ttk.Combobox(
            self, values=[n for _, n in self.inputs], state="readonly")
        self.in_box.pack(fill="x", **pad)
        if self.inputs:
            self.in_box.current(0)

        ttk.Label(self, text="Output (CABLE Input = virtual mic; "
                             "headphone = monitor):").pack(anchor="w", **pad)
        self.out_box = ttk.Combobox(
            self, values=[n for _, n in self.outputs], state="readonly")
        self.out_box.pack(fill="x", **pad)
        for i, (_, name) in enumerate(self.outputs):
            if "CABLE Input" in name:
                self.out_box.current(i)
                break
        else:
            if self.outputs:
                self.out_box.current(0)

        row = ttk.Frame(self); row.pack(fill="x", **pad)
        ttk.Label(row, text="Suara:").pack(side="left")
        self.voice = tk.StringVar(value="Sam")
        for name in ("Sam", "Maya"):
            ttk.Radiobutton(row, text=name, value=name, variable=self.voice,
                            command=self._voice_changed).pack(side="left")
        ttk.Label(row, text="  Chunk/latency:").pack(side="left")
        self.chunk = ttk.Combobox(row, values=["0.3", "0.5", "0.8"],
                                  state="readonly", width=6)
        self.chunk.current(1)
        self.chunk.pack(side="left")
        ttk.Label(row, text="detik").pack(side="left")

        ttk.Label(self, text="Pitch (semitone):").pack(anchor="w", **pad)
        self.pitch = tk.DoubleVar(value=PITCH_PRESET["Sam"])
        ttk.Scale(self, from_=-12, to=12, variable=self.pitch,
                  command=lambda v: self.pitch_label.config(
                      text=f"{float(v):+.0f}")).pack(fill="x", **pad)
        self.pitch_label = ttk.Label(self, text="+1")
        self.pitch_label.pack()

        self.meter = tk.Canvas(self, height=14, bg="#222222")
        self.meter.pack(fill="x", **pad)

        self.toggle = ttk.Button(self, text="Start", command=self._toggle,
                                 state="disabled")
        self.toggle.pack(pady=10, ipadx=30, ipady=6)
        ttk.Label(self, text="Virtual mic butuh VB-Cable (driver terpisah). "
                             "Tanpa itu app tetap jalan buat monitor.",
                  wraplength=430).pack(**pad)

    def _voice_changed(self):
        p = PITCH_PRESET[self.voice.get()]
        self.pitch.set(p)
        self.pitch_label.config(text=f"{p:+d}")

    def _set_status(self, text):
        self.after(0, lambda: self.status.config(text=text))

    def _load_engine(self):
        try:
            mdir = models_dir()
            os.makedirs(mdir, exist_ok=True)
            for fname, url in SUPPORT_FILES.items():
                dest = os.path.join(mdir, fname)
                if not os.path.exists(dest):
                    self._set_status(f"Download {fname} (sekali saja)...")
                    tmp = dest + ".part"
                    urllib.request.urlretrieve(url, tmp)
                    os.replace(tmp, dest)
            missing = [n for n in ("Sam", "Maya")
                       if not os.path.exists(os.path.join(mdir, n + ".onnx"))]
            if len(missing) == 2:
                self._set_status(
                    f"Model Sam.onnx/Maya.onnx belum ada di folder {mdir}")
                return
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from engine import VoiceEngine

            self.engine = VoiceEngine(mdir)
            voices = ", ".join(self.engine.available_voices())
            self._set_status(
                f"Siap. Suara: {voices} | {self.engine.provider_used}")
            self.after(0, lambda: self.toggle.config(state="normal"))
        except Exception as exc:
            self._set_status(f"Gagal menyiapkan model: {exc}")

    def _toggle(self):
        if self.streamer is None:
            try:
                in_dev = self.inputs[self.in_box.current()][0]
                out_dev = self.outputs[self.out_box.current()][0]
                self.streamer = Streamer(
                    self.engine, in_dev, out_dev, self.voice.get(),
                    float(self.pitch.get()), float(self.chunk.get()),
                    lambda lvl: setattr(self, "level", lvl),
                    self._set_status)
                self.streamer.start()
                self.toggle.config(text="Stop")
            except Exception as exc:
                messagebox.showerror("Gagal start", str(exc))
                self.streamer = None
        else:
            self.streamer.stop()
            self.streamer = None
            self.toggle.config(text="Start")
            self._set_status("Berhenti.")

    def _poll(self):
        w = self.meter.winfo_width() or 430
        level = min(1.0, self.level * 4)
        self.meter.delete("bar")
        self.meter.create_rectangle(
            0, 0, w * level, 14, fill="#3cb371", tags="bar")
        self.level *= 0.7
        self.after(60, self._poll)


if __name__ == "__main__":
    App().mainloop()
