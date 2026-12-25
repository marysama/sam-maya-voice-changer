# Sam/Maya Voice Changer (Desktop)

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
4. Pilih suara Sam (pitch +1) atau Maya (pitch +6), atur pitch/chunk.
5. Klik Start. Di Discord/game/OBS pilih mic `CABLE Output`.

## Teknis
- Pipeline: ContentVec 768 (50 fps, repeat x2) + RMVPE F0 (100 fps)
  -> RVC v2 ONNX export Applio -> 40 kHz.
- Tanpa FAISS .index (retrieval off): lebih ringan/stabil, kualitas
  sedikit di bawah versi index.
- Chunk 0,3/0,5/0,8 detik + konteks 0,25 detik, fade antar chunk.
  Latency realistis total sekitar 0,3-0,8 detik tergantung chunk dan PC.
- Model pendukung: vec-768-layer-12.onnx (361 MB) dan rmvpe.onnx
  (346 MB) dari HuggingFace NaruseMioShirakana/MoeSS-SUBModel.
  ContentVec MIT, RMVPE Apache-2.0 (upstream RVC/Applio).
