"""Analisis klaster eksploratif untuk dataset aktif, terpisah dari regresi."""

import re

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


SEED = 42
MAX_ROWS = 50_000
MAX_FEATURES = 30
MAX_CELLS = 600_000
MAX_SCORE = 1_000


def _mirip_id(nama):
    nama = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", str(nama)).lower()
    token = re.findall(r"[a-z0-9]+", nama)
    return bool(set(token) & {"id", "identifier", "kode", "code", "index", "indeks",
                              "nomor", "no", "nik", "nim", "uuid", "unnamed"})


def _silhouette(x, label):
    n = len(label)
    grup = np.unique(label)
    if not 1 < len(grup) < n:
        return None, 0
    if n <= MAX_SCORE:
        return silhouette_score(x, label), n
    rng = np.random.default_rng(SEED)
    # Wakili setiap klaster, termasuk klaster kecil, sebelum mengisi sisa sampel.
    wajib = [rng.choice(np.flatnonzero(label == g)) for g in grup]
    sisa = np.setdiff1d(np.arange(n), wajib, assume_unique=True)
    idx = np.r_[wajib, rng.choice(sisa, MAX_SCORE - len(wajib), replace=False)]
    return silhouette_score(x[idx], label[idx]), len(idx)


def halaman():
    st.header("Analisis klaster")
    st.write("K-Means mengelompokkan baris berdasarkan kemiripan fitur, tanpa label kelas sebenarnya. "
             "Nomor klaster hanya penanda kelompok, bukan peringkat atau prediksi target.")
    df = st.session_state.get("df")
    if df is None or len(df) < 2:
        st.info("Diperlukan sedikitnya dua baris pada dataset aktif.")
        return
    if len(df) > MAX_ROWS:
        st.warning("Batas analisis adalah 50.000 baris. Gunakan subset data yang lebih kecil.")
        return
    if not df.columns.is_unique:
        st.warning("Samakan format nama kolom dan beri nama yang berbeda pada setiap kolom.")
        return
    options = [c for c, t in df.dtypes.items() if pd.api.types.is_numeric_dtype(t)
               and not pd.api.types.is_bool_dtype(t) and not pd.api.types.is_complex_dtype(t)]
    if not options:
        st.info("Dataset aktif tidak memiliki kolom numerik untuk pengelompokan.")
        return
    cfg = st.session_state.get("cfg") or {}
    default = [c for c in cfg.get("num_feats", options)
               if c in options and c != cfg.get("target") and not _mirip_id(c)]
    batas = min(MAX_FEATURES, MAX_CELLS // len(df))
    with st.form("analisis_klaster_pengaturan"):
        fitur = st.multiselect("Fitur pembentuk klaster", options, default=default[:batas],
                               max_selections=batas, help="Target dan kolom bernama seperti ID tidak dipilih otomatis.")
        k = st.number_input("Jumlah klaster (k)", min_value=2, max_value=min(12, len(df)),
                            value=min(3, len(df)), step=1)
        jalan = st.form_submit_button("Bentuk klaster")
    if not jalan:
        return
    if not fitur:
        st.warning("Pilih sedikitnya satu fitur numerik.")
        return

    data = df.loc[:, fitur].astype(float).replace([np.inf, -np.inf], np.nan)
    variasi = data.nunique() > 1
    if not variasi.all():
        st.caption("Fitur kosong atau konstan diabaikan: " + ", ".join(map(str, variasi.index[~variasi])))
        data = data.loc[:, variasi]
    if data.empty:
        st.warning("Tidak ada fitur dengan sedikitnya dua nilai berbeda.")
        return
    posisi = np.flatnonzero(data.notna().any(axis=1))
    asli = data.iloc[posisi]
    lengkap = asli.fillna(asli.median())
    unik = len(lengkap.drop_duplicates())
    if k > unik:
        st.warning(f"Setelah imputasi hanya ada {unik} kombinasi fitur berbeda. Kurangi k atau ubah fitur.")
        return

    with st.spinner("Membentuk klaster dan menghitung jarak antarbaris…"), threadpool_limits(limits=1):
        x = StandardScaler().fit_transform(lengkap)
        if not np.isfinite(x).all():
            st.warning("Rentang angka terlalu besar untuk standardisasi. Ubah satuan fitur terlebih dahulu.")
            return
        label = KMeans(n_clusters=int(k), random_state=SEED, n_init=5, max_iter=100).fit_predict(x) + 1
        skor, n_skor = _silhouette(x, label)

    profil = asli.groupby(label).mean().add_prefix("Rerata · ")
    profil.index.name = "Klaster"
    profil.insert(0, "Jumlah baris", asli.groupby(label).size())
    st.subheader("Profil klaster")
    st.caption(f"{len(asli):,} dari {len(df):,} baris dikelompokkan. Baris tanpa nilai pada semua fitur "
               "yang digunakan tidak diberi klaster. Untuk K-Means, nilai kosong diisi median per fitur, "
               "lalu fitur distandardisasi. Tabel menampilkan rerata nilai teramati dalam satuan asli.")
    st.dataframe(profil, alt="Jumlah anggota dan rerata tiap fitur per klaster")
    if len(profil) < k:
        st.warning(f"Hanya {len(profil)} klaster terisi dari {k} yang diminta.")
    if skor is None:
        st.caption("Silhouette tidak terdefinisi: perlu sedikitnya dua klaster terisi dan jumlah klaster kurang dari jumlah baris.")
    else:
        dasar = "seluruh baris terkelompok" if n_skor == len(label) else f"sampel {n_skor} baris yang mewakili tiap klaster"
        st.metric("Silhouette", f"{skor:.3f}")
        st.caption(f"Dihitung pada {dasar} setelah standardisasi. Nilai mendekati 1 menunjukkan kelompok "
                   "lebih terpisah, sekitar 0 berarti tumpang tindih, dan nilai negatif mengindikasikan "
                   "sebagian baris lebih dekat ke kelompok lain. Skor ini tidak mengukur akurasi kelas.")

    anggota = pd.DataFrame({"Baris pada dataset aktif": np.arange(1, len(df) + 1),
                           "Klaster": pd.array([pd.NA] * len(df), dtype="Int64")})
    anggota.iloc[posisi, 1] = label
    st.subheader("Keanggotaan per baris")
    st.caption("Nomor baris mengikuti urutan dataset aktif mulai dari 1. Klaster kosong berarti baris tidak dinilai.")
    st.dataframe(anggota.head(100), hide_index=True, alt="Pratinjau keanggotaan hingga 100 baris pertama")
    st.download_button("Unduh keanggotaan semua baris (CSV)", anggota.to_csv(index=False).encode("utf-8-sig"),
                       file_name="keanggotaan_klaster.csv", mime="text/csv", on_click="ignore",
                       key="analisis_klaster_unduh")
