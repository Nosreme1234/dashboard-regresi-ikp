# Dashboard analisis regresi

Aplikasi Streamlit untuk mengeksplorasi tabel dan membandingkan metode regresi. Unggah CSV atau Excel dari **Sumber data**, pilih kolom target dan prediktor, lalu gunakan **Uji Seluruh Metode**. Tabel tanpa target dapat dibuka untuk eksplorasi. Pemodelan memerlukan target numerik yang bervariasi, minimal 20 observasi dengan target terisi, dan setidaknya satu prediktor yang dapat digunakan.

**Contoh → IKP 2025** menampilkan studi kasus 514 kabupaten/kota (Data Mining B, Kelompok 2) tanpa mengganti data kerja. Untuk mencoba metode sendiri pada data itu, pilih **Sumber data → Contoh IKP → Gunakan data contoh IKP**.

## Menjalankan di Lokal

Pastikan Python 3.10 ke atas sudah terpasang, lalu jalankan dari dalam folder ini supaya konfigurasi tema di `.streamlit/config.toml` ikut terbaca:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m streamlit run app.py --server.port 8502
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

- Pada instalasi lokal, dataset aktif dan pilihan analisis disimpan di SQLite. Melihat pratinjau file atau membuka studi kasus tidak mengganti dataset aktif.
