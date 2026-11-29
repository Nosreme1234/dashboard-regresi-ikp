# Dashboard Analisis Regresi IKP 2025

Aplikasi Streamlit untuk analisis regresi pada data Indeks Ketahanan Pangan (IKP) 2025 di 514 kabupaten/kota Indonesia (Tugas Besar Data Mining B, Kelompok 2). Pengguna juga dapat mengunggah data CSV atau Excel lain yang memiliki target numerik kontinu.

Dashboard online: https://dashboard-regresi-ikp.streamlit.app/

## Menjalankan di Lokal

Pastikan Python 3.10 ke atas sudah terpasang, lalu jalankan dari dalam folder ini supaya konfigurasi tema di `.streamlit/config.toml` ikut terbaca:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m streamlit run app.py
```

Di macOS atau Linux, aktifkan virtual environment dengan `source .venv/bin/activate`.

## Catatan Penggunaan

- Format unggahan yang didukung adalah CSV dan XLSX (pemisah koma maupun titik koma, serta format desimal Indonesia atau internasional).
- Di halaman Uji Seluruh Metode, pengujian bisa dijalankan bertahap per beberapa model supaya waktu tunggu tidak terlalu lama pada server gratis.
- Model hasil pelatihan yang diunduh dalam bentuk `.joblib` memakai kelas `ImputasiKelompok` dari `app.py`, sehingga perlu dimuat dari folder yang sama dengan `app.py`:

```python
import joblib
import pandas as pd
import app

paket = joblib.load("model_svr.joblib")
X_baru, _, _, _ = app.siapkan_data(pd.read_csv("data_baru.csv"), paket["cfg"], paket["info"])
prediksi = paket["model"].predict(X_baru)
```

- Aplikasi di Streamlit Community Cloud akan masuk mode tidur bila lama tidak diakses. Buka tautan dashboard sekitar 5 menit sebelum dipakai presentasi.
