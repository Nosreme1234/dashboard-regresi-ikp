"""Klasifikasi pada dataset aktif; tidak memakai pipeline atau hasil regresi."""

import re

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


_SEED = 42
_MAKS_BARIS, _MAKS_FITUR, _MAKS_KELAS = 25_000, 20, 30
# Hanya pengukuran dari tabel asal. Kolom tambahan (termasuk subindeks,
# ID prioritas dan hasil prediksi) tidak otomatis mendapat akses ke model IKP.
_INDIKATOR_IKP = frozenset({
    "produksi_padi", "luas_panen", "penduduk", "miskin", "pengeluaran", "pdrb",
    "tpak", "air_minum", "sanitasi", "rls", "uhh", "sarana_kesehatan", "bpjs", "stunting",
})
_CIRI_CONTOH = {"ikp", "kab_kota", "provinsi", "produksi_padi", "penduduk"}
_TERLARANG = re.compile(
    r"\b(id|rowid|uuid|identifier|identitas|no|nomor|kode|code|index|indeks|unnamed|nik|nim|"
    r"ikp\d*|fsva\d*|rank\w*|peringkat\w*|priorit\w*|urut\w*|label|kelas|class|"
    r"target|aktual|actual|prediksi|predicted|prediction|residu\w*|subindeks|subindex)\b"
)


def _nama(kolom):
    teks = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", str(kolom))
    teks = re.sub(r"([a-z])([A-Z])", r"\1 \2", teks)
    return re.sub(r"[\W_]+", " ", teks.casefold()).strip()


def _calon_fitur(df, target, cfg, fsva):
    # Tidak mengevaluasi rumus dari konfigurasi regresi. Kolom hasil rumus
    # juga tidak ditawarkan jika sudah dimaterialisasi dalam tabel aktif.
    turunan = [b.partition("=")[0].strip() for b in (cfg.get("derived") or "").splitlines() if "=" in b]
    dilarang = {_nama(c) for c in [target, cfg.get("target"), *turunan] if c is not None}
    numerik = [c for c, tipe in df.dtypes.items()
               if pd.api.types.is_integer_dtype(tipe) or pd.api.types.is_float_dtype(tipe)]
    hasil = []
    for c in numerik:
        nama = _nama(c)
        if fsva and c not in _INDIKATOR_IKP:
            continue
        if "ikp" in df and nama in {"ik", "ia", "ip"}:
            continue
        if _TERLARANG.search(nama) or any(
            f" {t} " in f" {nama} " or f" {nama} " in f" {t} " for t in dilarang if t
        ):
            continue
        hasil.append(c)
    return hasil


def _label_asli(kolom):
    """Pertahankan label asli (termasuk kode '01'); jangan membagi skor ke dalam kelas."""
    if pd.api.types.is_datetime64_any_dtype(kolom.dtype) or pd.api.types.is_timedelta64_dtype(kolom.dtype):
        raise ValueError("Tanggal atau durasi bukan label kelas. Pilih kolom kategori yang ingin diprediksi.")
    y = kolom.astype("string").str.strip()
    y = y.mask(y.eq("") | y.str.fullmatch(r"[+-]?(?:inf|infinity)", case=False, na=False))
    unik = y.dropna().unique()
    if len(unik) > _MAKS_KELAS:
        raise ValueError(f"Kolom ini memiliki {len(unik)} nilai berbeda. Pilih label kategori asli dengan "
                         f"paling banyak {_MAKS_KELAS} kelas. Skor dan ID tidak dibagi menjadi kelas.")
    if not isinstance(kolom.dtype, pd.CategoricalDtype):
        angka = pd.to_numeric(pd.Series(unik, dtype="string").str.replace(",", ".", regex=False),
                              errors="coerce").dropna()
        if (angka % 1 != 0).any():
            raise ValueError("Kolom berisi angka pecahan. Gunakan regresi untuk skor kontinu, atau sediakan "
                             "label kategori yang sudah didefinisikan pada sumber data.")
    return y


def _label_fsva(ikp):
    # Tabel 4 FSVA Nasional Tahun 2025 memakai skor terbitan dua desimal.
    # Jangan membulatkan skor yang tidak sesuai presisi sumber di sekitar batas.
    nilai = pd.to_numeric(ikp, errors="coerce")
    sah = nilai.between(0, 100) & nilai.eq(nilai.round(2))
    y = pd.Series(pd.NA, index=ikp.index, dtype="string")
    y.loc[sah & nilai.le(61.47)] = "Prioritas 1–3"
    y.loc[sah & nilai.ge(61.48)] = "Prioritas 4–6"
    return y


def _bagi_berstrata(y):
    """Acak dalam setiap kelas: sekitar 20% uji, minimal satu pada kedua bagian."""
    rng = np.random.RandomState(_SEED)
    latih, uji = [], []
    for _, kelompok in y.groupby(y, sort=True):
        n = len(kelompok)
        if n < 2:
            raise ValueError("Ada kelas dengan satu observasi. Tambahkan data berlabel untuk kelas itu "
                             "agar kelas terwakili di data latih dan uji. Kelas tidak dibuang atau digabung.")
        n_uji = min(n - 1, max(1, round(0.20 * n)))
        a, b = train_test_split(kelompok.index.to_numpy(), test_size=n_uji, random_state=rng)
        latih.extend(a)
        uji.extend(b)
    return rng.permutation(latih), rng.permutation(uji)


def _evaluasi(df, y, fitur, latih, uji, kelas):
    # Indeks di sini posisi baris, juga aman bila indeks asli df berulang.
    x = df.loc[:, fitur].astype("float64").replace([np.inf, -np.inf], np.nan)
    x_latih = x.iloc[latih]
    y_latih, y_uji = y.loc[latih], y.loc[uji]
    pakai = x_latih.columns[x_latih.nunique() > 1].tolist()
    # Satu nilai tetap per kelas adalah calon salinan/encoding label, termasuk
    # dummy satu kelas. Uji ini konservatif; bukan pengganti pemeriksaan asal data.
    per_kelas = x_latih[pakai].groupby(y_latih.to_numpy())
    proksi = per_kelas.nunique().le(1).all()
    pakai = [c for c in pakai if not proksi[c]]
    if not pakai:
        raise ValueError("Tidak ada prediktor yang dapat dipakai. Pada data latih, semua pilihan kosong, "
                         "konstan, atau nilainya tetap untuk setiap kelas (kemungkinan salinan label).")
    praproses = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    a = praproses.fit_transform(x_latih[pakai])
    b = praproses.transform(x.iloc[uji][pakai])
    model = {
        "Regresi logistik": LogisticRegression(class_weight="balanced", max_iter=200),
        "Pohon keputusan": DecisionTreeClassifier(max_depth=5, min_samples_leaf=2,
                                                  class_weight="balanced", random_state=_SEED),
    }
    skor, matriks = [], {}
    for nama, estimator in model.items():
        pred = estimator.fit(a, y_latih.to_numpy(dtype=str)).predict(b)
        skor.append({"Model": nama, "Akurasi": accuracy_score(y_uji, pred),
                     "F1 makro": f1_score(y_uji, pred, labels=kelas, average="macro", zero_division=0)})
        matriks[nama] = pd.DataFrame(confusion_matrix(y_uji, pred, labels=kelas),
                                     index=pd.Index(kelas, name="Kelas aktual"), columns=kelas)
    return pd.DataFrame(skor), matriks, pakai


def halaman():
    st.title("Klasifikasi")
    st.caption("Bandingkan regresi logistik dan pohon keputusan untuk memprediksi kelas pada baris baru.")
    df = st.session_state.get("df")
    if df is None or df.empty:
        st.info("Pilih dataset berlabel di Sumber data untuk memulai.")
        return
    if not df.columns.is_unique:
        st.warning("Nama kolom harus unik. Bedakan nama kolom yang sama di sumber data.")
        return
    if len(df) > _MAKS_BARIS:
        st.warning("Analisis dibatasi 25.000 baris agar ringan di server. Gunakan sampel representatif "
                   "yang tetap mencakup kelas minoritas; halaman ini tidak mengambil sampel otomatis.")
        return
    cfg = st.session_state.get("cfg") or {}
    fsva = False
    if "ikp" in df and (st.session_state.get("sumber") == "Contoh IKP 2025" or _CIRI_CONTOH.issubset(df.columns)):
        fsva = st.toggle("Gunakan kelompok prioritas FSVA 2025 sebagai target", key="klas_fsva",
                         help="Aktifkan hanya untuk IKP kabupaten/kota 2025 pada skala 0–100.")
    if fsva:
        target = "ikp"
        st.markdown("Menurut **Badan Pangan Nasional, FSVA Nasional Tahun 2025, Tabel 4**, "
                    "IKP sampai **61,47** termasuk prioritas 1–3 (rentan), sedangkan IKP mulai "
                    "**61,48** termasuk prioritas 4–6 (tahan). Label ini menggabungkan enam prioritas "
                    "resmi menjadi dua kelas, bukan menentukan ulang batas dari sampel.")
        st.caption("Hanya skor 0–100 dengan paling banyak dua angka desimal yang digunakan. "
                   "IKP dipakai untuk membentuk label saja. Beberapa indikator berkaitan dengan "
                   "komponen indeks, sehingga hasil tidak membuktikan sebab-akibat.")
        y = _label_fsva(df[target])
    else:
        target = st.selectbox("Kolom label asli", df.columns.tolist(), index=None,
                              placeholder="Pilih kolom kelas", key="klas_target",
                              help="Pilih kategori, benar/salah, atau kode bilangan bulat yang memang "
                                   "mewakili kelas. Jangan pilih ID, hasil klaster, atau besaran kontinu.")
        if target is None or target not in df:
            return
        try:
            y = _label_asli(df[target])
        except ValueError as e:
            st.warning(str(e))
            return

    y = y.reset_index(drop=True).dropna()
    jumlah = y.value_counts().sort_index().rename("Total")
    kelas = jumlah.index.tolist()
    st.subheader("Jumlah observasi per kelas")
    st.caption(f"{len(y)} dari {len(df)} baris memiliki label valid. "
               f"{len(df) - len(y)} baris tanpa label valid tidak disertakan.")
    if len(kelas) < 2:
        if len(kelas):
            st.dataframe(jumlah.rename_axis("Kelas"), alt="Jumlah observasi kelas yang tersedia")
        st.warning("Diperlukan setidaknya dua kelas berbeda. Pilih label lain atau tambahkan data berlabel.")
        return
    try:
        latih, uji = _bagi_berstrata(y)
    except ValueError as e:
        st.dataframe(jumlah.rename_axis("Kelas"), alt="Jumlah observasi sebelum pembagian")
        st.warning(str(e))
        return
    tabel = pd.concat([jumlah, y.loc[latih].value_counts().rename("Latih"),
                       y.loc[uji].value_counts().rename("Uji")], axis=1).rename_axis("Kelas")
    st.dataframe(tabel, alt="Jumlah total, latih, dan uji untuk setiap kelas")
    st.caption(f"Pembagian acak berstrata (benih {_SEED}): {len(latih)} baris latih dan {len(uji)} "
               "baris uji. Sekitar 20% dari tiap kelas masuk data uji, minimal satu baris per bagian.")
    if tabel["Uji"].min() < 5:
        st.warning("Setidaknya satu kelas memiliki kurang dari lima contoh uji. Satu kesalahan saja "
                   "dapat mengubah F1 kelas tersebut secara besar.")

    opsi = _calon_fitur(df, target, cfg, fsva)
    if not opsi:
        st.info("Tidak ada prediktor numerik yang tersedia setelah target, ID, peringkat, dan kolom "
                "terkait label dikeluarkan. Tambahkan pengukuran yang independen dari label.")
        return
    fitur = st.multiselect("Prediktor numerik", opsi, default=opsi if fsva else [],
                           max_selections=_MAKS_FITUR, key=f"klas_fitur_{fsva}_{target}",
                           placeholder="Pilih pengukuran yang tersedia sebelum kelas diketahui",
                           help="Jangan sertakan skor pembentuk kelas, salinan atau kode label, peringkat, "
                                "maupun hasil yang baru diketahui sesudah kejadian. Nama kolom saja "
                                "tidak cukup untuk mendeteksi semua kebocoran.")
    setuju = fsva or st.checkbox("Saya sudah memeriksa bahwa target adalah kelas asli dan prediktor "
                                 "bukan sumber atau turunan label.", key=f"klas_asal_{target}")
    if not st.button("Bandingkan dua model", type="primary", key="klas_banding",
                     disabled=not fitur or not setuju or not set(fitur).issubset(opsi)):
        return
    try:
        with st.spinner("Melatih model pada data latih…"):
            skor, matriks, pakai = _evaluasi(df, y, fitur, latih, uji, kelas)
    except ValueError as e:
        st.warning(f"Model tidak dapat dihitung. Periksa nilai prediktor. {e}")
        return
    gugur = [c for c in fitur if c not in pakai]
    if gugur:
        st.info("Prediktor tidak dipakai karena kosong, konstan, atau diduga mengodekan kelas pada "
                "data latih: " + ", ".join(map(str, gugur)))
    st.subheader("Hasil pada data uji")
    st.dataframe(skor.round(3), hide_index=True, alt="Perbandingan akurasi dan F1 makro kedua model")
    st.caption("Akurasi adalah proporsi prediksi yang benar. F1 makro memberi bobot yang sama pada tiap "
               "kelas. Kedua model memakai baris uji yang sama; median, skala, dan bobot kelas dihitung "
               "hanya dari data latih.")
    st.warning("Satu pembagian data uji hanya memberi perbandingan awal, bukan bukti model terbaik. "
               "Jangan menyetel model dari skor ini. Untuk wilayah, waktu, atau subjek yang berulang, "
               "uji lagi pada kelompok atau periode terpisah sebelum digunakan.")
    st.subheader("Matriks kebingungan")
    st.caption("Baris menunjukkan kelas aktual, kolom menunjukkan prediksi. Diagonal menghitung prediksi benar.")
    for nama, cm in matriks.items():
        st.markdown(f"**{nama}**")
        st.dataframe(cm, alt=f"Jumlah prediksi menurut kelas aktual dan prediksi untuk {nama}")
