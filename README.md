# Sam/Maya Voice Changer v2 (Desktop)

Aplikasi desktop Windows untuk voice changer Sam/Maya. Tanpa browser,
tanpa VCClient. GUI Tkinter + ONNX Runtime (DirectML untuk AMD Ryzen
5600G, fallback CPU otomatis kalau DirectML gagal).

## Cara pakai
1. Extract zip, taruh `Sam.onnx` dan `Maya.onnx` di folder `models`
   di samping exe (kalau belum ada di paketmu).
2. Double-click `SamMayaVoiceChanger.exe`. Pertama kali app download
   model pendukung ContentVec + RMVPE (sekali saja).
3. Pilih microphone, pilih output: `CABLE Input` untuk virtual mic
   (butuh driver VB-Cable terpisah), atau headphone untuk monitor.
4. Pilih suara Sam (pitch +1) atau Maya (pitch +6), mode, NR, chunk.
5. Klik Start. Di Discord/game/OBS pilih mic `CABLE Output`.

## Setting rekomendasi
- **Rumah bising / banyak suara luar**: Mode **Bicara**, NR **Kuat**,
  AGC on, chunk **0,5**. Noise kendaraan/ruangan ditekan kuat; suara
  orang lain yang jelas bicara berkurang tapi tidak hilang 100%
  (tidak ada NR yang bisa itu tanpa memakan suara sendiri).
- **Bisik / suara lembut**: Mode **Bisik**, NR **Kuat**, AGC on.
  Bisik dideteksi dan dilindungi supaya tidak dibuang NR, lalu
  diangkat AGC. Di mode Bicara bisik akan jauh lebih pelan.
- **Nyanyi / humming**: Mode **Nyanyi** (chunk minimal 0,5, konteks
  0,5 dtk, F0 smoothing + koreksi lonjakan oktaf), NR Kuat/Ringan.
- **Bicara cepat / tawa / repetitif (rara, hahaha)**: Mode Bicara,
  chunk **0,3–0,5**. Chunk 0,8 bikin transisi cepat lebih bubur.
- Mode/NR/AGC/pitch bisa diganti saat jalan; chunk berlaku saat Start.
- Status bar menampilkan provider (DirectML/CPU), backend NR, gain
  AGC, indikator BISIK, waktu konversi, dan estimasi latency.

## Teknis
- Pipeline: mic 16 kHz -> pre-gain -> noise reduction -> AGC ->
  kompresor/limiter -> ContentVec 768 (50 fps, repeat x2) + RMVPE
  F0 (100 fps, smoothing per-run voiced + koreksi oktaf) -> RVC v2
  ONNX export Applio -> 40 kHz -> leveler -> crossfade 30 ms.
- Noise reduction: RNNoise (binary dari pyrnnoise, dimuat via ctypes;
  lisensi BSD-3-Clause) + spectral gate ringan + expander jeda.
  Kalau binary RNNoise gagal dimuat, otomatis fallback spectral gate
  murni tanpa crash. Mode Ringan = RNNoise campuran 72%, Kuat = 100%
  + lapisan tambahan. Deteksi bisik (level + energi frekuensi tinggi)
  mengurangi kekuatan NR dan menaikkan floor gate supaya bisik tidak
  dianggap noise.
- AGC: pre-gain mengangkat sinyal kecil sebelum NR, post-AGC +
  kompresor soft-knee + soft limiter sesudahnya; gain diramp halus
  antar chunk dan tidak mengangkat jeda noise.
- Chunk 0,3/0,5/0,8 detik + konteks 0,35 dtk (nyanyi 0,5 dtk).
  Latency realistis total sekitar chunk + waktu konversi + buffer,
  ditampilkan di status bar.
- Tanpa FAISS .index (retrieval off): lebih ringan/stabil, kualitas
  sedikit di bawah versi index.
- Model pendukung: vec-768-layer-12.onnx dan rmvpe.onnx dari
  HuggingFace NaruseMioShirakana/MoeSS-SUBModel. ContentVec MIT,
  RMVPE Apache-2.0 (upstream RVC/Applio). Model Sam/Maya tidak
  disertakan di repo/zip publik.

## Referensi yang dipakai tekniknya (riset 26 Des 2026)
- **w-okada/voice-changer (VCClient, MIT)**: pola chunk + konteks
  ekstra + crossfade/SOLA dan latency accounting. App ini tetap
  desktop native sendiri, bukan VCClient/browser.
- **RNNoise (Xiph, BSD-3-Clause)**: NR utama, sangat ringan di CPU,
  VAD bawaan dipakai untuk gating AGC/expander.
- **RVC-Project (MIT) / RMVPE (Apache-2.0)**: pipeline konversi dan
  F0 yang sudah dipakai sejak v1; RMVPE memang dirancang robust
  untuk vokal/nyanyi.
- **noise-suppression-for-voice (werman)**: ide VAD grace period dan
  wet/dry mix supaya awal/akhir kata dan bisik tidak kepotong
  (diimplementasikan sebagai proteksi bisik + expander ramp).

## Yang ditolak dan kenapa
- **DeepFilterNet3 (MIT/Apache-2.0)**: kualitas NR lebih bagus, tapi
  2,1M parameter, 48 kHz, runtime PyTorch/Rust berat untuk paket
  PyInstaller dan beban CPU saat gaming di 5600G tanpa VGA. Kandidat
  v3 kalau mau NR lebih kuat lagi.
- **GTCRN (MIT, 48K parameter, ONNX)**: sudah dites langsung; di test
  kami bisik tertekan sampai -53 dBFS (dianggap noise) dan loop
  Python per-frame RTF 0,24–0,31. Tidak aman buat bisik/hum/tawa.
- **Beatrice (proprietary)**, model suara orang lain: tidak dipakai.
  Hanya model Sam/Maya milik user sendiri.
- **CREPE**: RMVPE lebih robust buat nyanyi ekspresif dan sudah
  terintegrasi; CREPE menambah dependensi tanpa keuntungan jelas.

## Test
`tests/test_pipeline.py` — audio sintetis (bukan suara user): suara
kecil -38 dBFS, bicara+bisik dengan noise luar, melodi 220–440 Hz
vibrato, tawa, repetitif, bicara cepat, hum. Jalankan:
`.venv/bin/python tests/test_pipeline.py`
(butuh `pip install --no-deps pyrnnoise` dan model test lokal).
