"""Eksplorasi wilayah dan autokorelasi indikator pada data kerja dashboard."""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


BATAS_LOKASI = 1500
PERMUTASI = 199
SEED = 42


def _angka(kolom):
    nilai = pd.to_numeric(kolom, errors="coerce").astype("float64")
    return nilai.where(np.isfinite(nilai))


def _indeks(opsi, *nama):
    for usulan in nama:
        for i, kol in enumerate(opsi):
            if str(kol).strip().casefold() == str(usulan).strip().casefold():
                return i
    return None


def _ringkasan(df, indikator, nilai):
    st.subheader("Perbandingan antarwilayah")
    opsi = [c for c in df.columns if c != indikator]
    wilayah = st.selectbox("Kelompokkan menurut", opsi, index=_indeks(opsi, "provinsi", "wilayah", "kab_kota"),
                          placeholder="Pilih nama atau kode wilayah", key="spasial_wilayah")
    if wilayah is None:
        st.caption("Pilih kolom wilayah untuk membandingkan nilai indikator tanpa koordinat.")
        return
    grup = df[wilayah].astype("string").str.strip().replace("", pd.NA)
    tabel = nilai.groupby(grup, sort=True).agg(["size", "count", "mean", "median", "std", "min", "max"])
    tabel.columns = ["Baris", "Nilai valid", "Rata-rata", "Median", "Simpangan baku", "Minimum", "Maksimum"]
    tabel.index.name = "Kelompok wilayah"
    tabel = tabel.sort_values("Rata-rata", ascending=False, kind="stable")
    st.caption(f"{indikator} menurut {wilayah}. Tiap baris berbobot sama. "
               f"{grup.isna().sum()} baris tanpa wilayah tidak disertakan. "
               "Simpangan baku sampel memerlukan sedikitnya dua nilai valid.")
    if tabel.empty:
        st.info("Kolom wilayah ini kosong. Pilih kolom lain.")
    else:
        st.dataframe(tabel.head(1000), alt=f"Statistik {indikator} per {wilayah}")
        if len(tabel) > 1000:
            st.caption(f"Ditampilkan 1.000 dari {len(tabel)} kelompok, diurutkan menurut rata-rata.")


def _lokasi(lintang, bujur, nilai):
    valid = lintang.between(-90, 90) & bujur.between(-180, 180) & nilai.notna()
    titik = pd.DataFrame({"lat": lintang[valid], "lon": bujur[valid], "nilai": nilai[valid]})
    # +180 dan -180 adalah meridian yang sama; bujur tidak membedakan titik di kutub.
    titik.loc[titik.lon == 180, "lon"] = -180
    titik.loc[titik.lat.abs() == 90, "lon"] = 0
    lokasi = titik.groupby(["lat", "lon"], sort=True).nilai.agg(nilai="mean", baris="size").reset_index()
    return lokasi, len(titik)


def _moran(lokasi, k):
    """kNN berarah berbobot 1/k; masukan lokasi unik terurut berdasarkan koordinat."""
    lat, lon = np.radians(lokasi[["lat", "lon"]].to_numpy()).T
    n = len(lat)
    tetangga = np.empty((n, k), dtype=np.intp)
    cos_lat = np.cos(lat)
    for i in range(n):
        # Haversine monoton terhadap jarak busur; satu vektor jarak, tanpa matriks n x n.
        jarak = np.sin((lat - lat[i]) / 2)**2 + cos_lat * cos_lat[i] * np.sin((lon - lon[i]) / 2)**2
        jarak[i] = np.inf
        tetangga[i] = np.argsort(jarak, kind="stable")[:k]

    x = lokasi.nilai.to_numpy()
    x = x / np.max(np.abs(x))  # I invarian terhadap skala; hindari luapan saat menguadratkan.
    z = x - x.mean()
    penyebut = z @ z

    def statistik(v):
        return (v @ v[tetangga].mean(axis=1)) / penyebut

    observasi = statistik(z)
    harapan = -1 / (n - 1)
    ekstrem = 0
    rng = np.random.default_rng(SEED)
    for _ in range(PERMUTASI):
        selisih = abs(statistik(rng.permutation(z)) - harapan)
        ambang = abs(observasi - harapan)
        ekstrem += int(selisih >= ambang or np.isclose(selisih, ambang, rtol=1e-12, atol=1e-14))
    return observasi, harapan, (1 + ekstrem) / (1 + PERMUTASI)


def halaman():
    st.header("Analisis spasial")
    df = st.session_state.get("df")
    if df is None or df.empty:
        st.info("Pilih dataset di Sumber data untuk membandingkan wilayah.")
        return
    numerik = list(df.select_dtypes(include="number", exclude=["timedelta", "complex"]).columns)
    if not numerik:
        st.info("Tentukan kolom numerik di Sumber data, misalnya skor IKP, lalu buka kembali halaman ini.")
        return
    target = (st.session_state.get("cfg") or {}).get("target")
    indikator = st.selectbox("Indikator numerik", numerik, index=_indeks(numerik, "ikp", target) or 0,
                             key="spasial_indikator")
    nilai = _angka(df[indikator])
    _ringkasan(df, indikator, nilai)

    st.subheader("Sebaran titik dan Moran’s I")
    st.caption("Untuk data IKP tanpa koordinat, gunakan perbandingan antarwilayah di atas. "
               "Untuk melihat pola titik, tambahkan lintang dan bujur WGS84 (derajat desimal) dari sumber "
               "yang terverifikasi. Cocokkan berdasarkan kode daerah, bukan urutan baris, lalu muat kembali data.")
    opsi = [c for c in numerik if c != indikator]
    if len(opsi) < 2:
        st.info("Diperlukan dua kolom koordinat numerik selain indikator.")
        return
    kiri, kanan = st.columns(2)
    lat = kiri.selectbox("Lintang (−90 hingga 90)", opsi, index=None, placeholder="Pilih kolom lintang asli",
                         key="spasial_lat")
    lon = kanan.selectbox("Bujur (−180 hingga 180)", [c for c in opsi if c != lat], index=None,
                          placeholder="Pilih kolom bujur asli", key="spasial_lon")
    if lat is None or lon is None:
        return
    lokasi, valid = _lokasi(_angka(df[lat]), _angka(df[lon]), nilai)
    n = len(lokasi)
    st.caption(f"{valid} dari {len(df)} baris valid · {n} lokasi unik. "
               f"{len(df) - valid} baris dikeluarkan karena koordinat atau indikator tidak valid. "
               "Pada koordinat yang sama, nilai indikator dirata-ratakan menjadi satu titik.")
    if not n:
        st.warning("Tidak ada titik valid. Periksa kolom, satuan koordinat, dan nilai indikator.")
        return
    if n > BATAS_LOKASI:
        st.warning(f"Batas analisis {BATAS_LOKASI} lokasi unik. Muat subset wilayah atau periode yang ingin "
                   "dibandingkan. Tidak ada lokasi yang dipilih secara otomatis.")
        return
    fig = px.scatter_geo(lokasi, lat="lat", lon="lon", color="nilai", hover_data=["baris"],
                         labels={"nilai": str(indikator), "baris": "Baris di lokasi", "lat": "Lintang", "lon": "Bujur"},
                         color_continuous_scale="Viridis", projection="natural earth")
    fig.update_geos(fitbounds="locations" if n > 1 else False, showcountries=True)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, alt=f"Sebaran {n} lokasi dengan warna menurut {indikator}")
    if n < 3 or lokasi.nilai.nunique() < 2:
        st.info("Moran’s I memerlukan sedikitnya tiga lokasi unik dan nilai indikator yang bervariasi antarlokasi.")
        return
    k_max = min(10, n - 2)  # Graf lengkap memberi I konstan pada setiap permutasi.
    k = st.selectbox("Jumlah tetangga terdekat (k)", range(1, k_max + 1), index=min(4, k_max) - 1,
                     key="spasial_k")
    if st.button("Hitung Moran’s I global", key="spasial_hitung"):
        i, acak, p = _moran(lokasi, k)
        st.markdown(f"**Moran’s I = {i:.3f}** · Nilai harapan acak = {acak:.3f} · p permutasi dua sisi = {p:.3f}")
        st.caption(f"Setiap lokasi memiliki {k} tetangga menurut jarak permukaan bola, tanpa dirinya sendiri, "
                   f"dengan bobot 1/{k}. Jarak seri diurutkan menurut lintang lalu bujur. "
                   f"Nilai indikator diacak antarlokasi {PERMUTASI} kali (seed {SEED}) pada jaringan tetap. "
                   "Nilai p membandingkan jarak I dari nilai harapan acak, dengan koreksi tambah satu.")
        if p > 0.05:
            st.info("Pada taraf 5%, pola global belum dapat dibedakan dari pengacakan nilai antarlokasi.")
        elif i > acak:
            st.info("Pada taraf 5%, lokasi bertetangga cenderung memiliki nilai lebih mirip daripada hasil pengacakan.")
        else:
            st.info("Pada taraf 5%, lokasi bertetangga cenderung memiliki nilai lebih berbeda daripada hasil pengacakan.")
        st.caption("Hasil berlaku untuk lokasi dan k yang dipilih. Uji global tidak menunjukkan letak klaster tertentu.")
