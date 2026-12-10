"""Aplikasi Streamlit: Penjadwalan Kuliah TI UPR dengan Algoritma Genetika.

Jalankan:  streamlit run app.py
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.data_loader import DATA_DIR, load_data
from src.export import csv_bytes, excel_bytes, jadwal_panjang, tabel_mingguan
from src.fitness import KERAS, Bobot
from src.ga import GAConfig, jalankan_ga
from src.pembanding import ag_uts, greedy, hill_climbing, simulated_annealing
from src.verifier import verifikasi

st.set_page_config(page_title="Penjadwalan Kuliah AG", page_icon="🗓️", layout="wide")
D = GAConfig()
W = Bobot()
KET = {
    "H1": "Dosen mengajar dua kelas bersamaan", "H2": "Ruang dipakai dua kelas bersamaan",
    "H3": "Mahasiswa punya dua kuliah bersamaan", "H4": "Kapasitas ruang kurang",
    "H5": "Kelas A dan B tidak paralel", "S1": "Dosen mengajar di luar hari preferensi",
    "S2": "Jeda kosong mahasiswa", "S3": "Mahasiswa lebih dari 2 sesi sehari",
    "S4": "Dosen lebih dari 2 sesi sehari", "S5": "Kelas sore (14.30 ke atas)",
    "S6": "Kelas kecil di ruang besar",
}

st.header("Penjadwalan Kuliah dengan Algoritma Genetika")
st.caption("Teknik Informatika, Universitas Palangka Raya. Semester Ganjil 2026/2027. Kelompok 3.")

# ------------------------------------------------------------------- panel kiri
with st.sidebar:
    st.header("1. Data")
    sumber = st.radio("Sumber data", ["TI UPR, 61 sesi", "TI UPR, 49 kelas asli", "Unggah CSV sendiri"],
                      help="61 sesi = 49 kelas pada jadwal resmi + 12 sesi praktikum (asumsi).")
    unggah = {}
    if sumber == "Unggah CSV sendiri":
        for n in ("matkul", "ruang", "slot", "pref_dosen"):
            unggah[n] = st.file_uploader(f"{n}.csv" + (" (opsional)" if n == "pref_dosen" else ""), type="csv")
            st.download_button(f"Contoh {n}.csv", (DATA_DIR / f"{n}.csv").read_bytes(), f"{n}.csv", "text/csv",
                               key=f"contoh_{n}")

    st.header("2. Parameter AG")
    pop = st.select_slider("Ukuran populasi", [20, 50, 100, 150, 200, 300], D.pop_size)
    anggaran = st.select_slider("Anggaran evaluasi", [2_000, 5_000, 10_000, 20_000, 40_000], D.maks_evaluasi,
                                help="Jumlah jadwal yang dinilai. Generasi = anggaran dibagi populasi.")
    pc = st.slider("Probabilitas crossover", 0.0, 1.0, D.pc, 0.05)
    pm = st.slider("Probabilitas mutasi", 0.0, 0.2, D.pm, 0.005, format="%.3f")
    seleksi = st.selectbox("Seleksi", ["turnamen", "ranking", "roulette"],
                           ["turnamen", "ranking", "roulette"].index(D.seleksi))
    seed = st.number_input("Seed", 0, 10**6, 1)
    with st.expander("Operator dan bobot"):
        xo = st.selectbox("Crossover", ["unit", "uniform", "satu_titik"])
        mut = st.selectbox("Mutasi", ["unit", "acak"])
        adaptif = st.checkbox("Mutasi adaptif", D.adaptif)
        rep = st.checkbox("Repair operator", D.repair)
        imig = st.checkbox("Random immigrants", D.imigran > 0)
        st.divider()
        w = Bobot(
            st.number_input("Bobot kendala keras", 1.0, 1000.0, W.keras, 10.0),
            *[st.number_input(f"{s}: {KET[s]}", 0.0, 20.0, getattr(W, s.lower()), 0.5)
              for s in ("S1", "S2", "S3", "S4", "S5", "S6")])
    mulai = st.button("Jalankan AG", type="primary", width="stretch")

# ------------------------------------------------------------------------- data
try:
    if sumber == "Unggah CSV sendiri":
        if not all(unggah[n] for n in ("matkul", "ruang", "slot")):
            st.info("Unggah matkul.csv, ruang.csv, dan slot.csv di panel kiri. Contoh formatnya bisa diunduh di sana.")
            st.stop()
        for f in unggah.values():
            if f:
                f.seek(0)
        pref = unggah["pref_dosen"]
        data = load_data(unggah["matkul"], unggah["ruang"], unggah["slot"],
                         pref if pref else DATA_DIR / "_tanpa_preferensi.csv")
    else:
        data = load_data(hanya_jadwal="49" in sumber)
except Exception as e:                                  # pesan jelas bila CSV salah format
    st.error(f"Data tidak bisa dipakai: {e}")
    st.stop()

cfg = GAConfig(pop_size=pop, maks_evaluasi=anggaran, pc=pc, pm=pm, seleksi=seleksi, crossover=xo, mutasi=mut,
               adaptif=adaptif, repair=rep, imigran=D.imigran if imig else 0, seed=int(seed), bobot=w)
tanda = (sumber, data.n_gen, data.n_ruang, data.n_slot)

tempat = st.empty()          # selalu ada, supaya tab yang sedang dibuka tidak kembali ke awal
if mulai:
    bar = tempat.progress(0.0, "Menjalankan AG...")

    def lapor(h, n, maks):
        if len(h.riwayat_terbaik) % 5 == 0:
            bar.progress(min(1.0, n / maks), f"Evaluasi {n:,} dari {maks:,}. Penalti terbaik {h.riwayat_terbaik[-1]:.0f}")

    st.session_state["hasil"] = (tanda, jalankan_ga(data, cfg, callback=lapor), w)
    st.session_state.pop("banding", None)
    tempat.empty()

simpan = st.session_state.get("hasil")
hasil = simpan[1] if simpan and simpan[0] == tanda else None

t_jadwal, t_grafik, t_banding, t_data = st.tabs(["Jadwal", "Konvergensi", "Perbandingan metode", "Data"])

with t_data:
    a, b, c, d = st.columns(4)
    a.metric("Sesi kuliah", data.n_gen)
    b.metric("Dosen", len(data.nama_dosen))
    c.metric("Ruang", data.n_ruang)
    d.metric("Slot waktu", data.n_slot)
    st.dataframe(pd.DataFrame([{"Kode": s.kode, "Mata kuliah": s.matkul, "Kelas": s.kelas, "Jenis": s.jenis,
                                "Kelompok": "; ".join(s.kelompok), "Dosen": "; ".join(s.dosen),
                                "Mahasiswa": s.jumlah_mhs} for s in data.sesi]), hide_index=True)
    k1, k2 = st.columns(2)
    k1.dataframe(data.ruang, hide_index=True)
    k2.dataframe(data.slot, hide_index=True)

if hasil is None:
    for t in (t_jadwal, t_grafik, t_banding):
        t.info("Atur parameter di panel kiri, lalu tekan **Jalankan AG**.")
    st.stop()

# ----------------------------------------------------------------------- jadwal
with t_jadwal:
    v = verifikasi(hasil.kromosom, data)
    a, b, c, d = st.columns(4)
    a.metric("Pelanggaran keras", hasil.rincian["keras"])
    b.metric("Penalti lunak", f"{hasil.rincian['lunak']:.0f}")
    c.metric("Generasi", hasil.generasi)
    d.metric("Waktu", f"{hasil.waktu:.1f} detik")
    if v["valid"]:
        st.success("Jadwal valid. Verifikator independen tidak menemukan bentrok.")
    else:
        st.error("Jadwal masih bentrok:\n\n" + "\n".join(f"- {x}" for x in v["detail"][:15]))

    p1, p2 = st.columns([1, 2])
    mode = p1.selectbox("Lihat menurut", ["Kelompok mahasiswa", "Dosen", "Ruang", "Semua"])
    if mode == "Kelompok mahasiswa":
        tabel = tabel_mingguan(hasil.kromosom, data, kelompok=p2.selectbox("Kelompok", data.nama_kelompok))
    elif mode == "Dosen":
        tabel = tabel_mingguan(hasil.kromosom, data, dosen=p2.selectbox("Dosen", data.nama_dosen))
    elif mode == "Ruang":
        tabel = tabel_mingguan(hasil.kromosom, data, ruang=p2.selectbox("Ruang", data.ruang["nama_ruang"]))
    else:
        tabel = tabel_mingguan(hasil.kromosom, data)
    st.table(tabel.replace("\n", "  \n", regex=True))

    u1, u2, _ = st.columns([1, 1, 2])
    u1.download_button("Unduh Excel", excel_bytes(hasil.kromosom, data), "jadwal_ti.xlsx", type="primary",
                       width="stretch")
    u2.download_button("Unduh CSV", csv_bytes(hasil.kromosom, data), "jadwal_ti.csv", width="stretch")
    with st.expander("Rincian pelanggaran tiap kendala"):
        st.dataframe(pd.DataFrame([{"Kode": k, "Jenis": "Keras" if k in KERAS else "Lunak", "Kendala": KET[k],
                                    "Pelanggaran": hasil.rincian[k]} for k in KET]), hide_index=True)
    with st.expander("Daftar jadwal lengkap"):
        st.dataframe(jadwal_panjang(hasil.kromosom, data), hide_index=True)

# ------------------------------------------------------------------ konvergensi
with t_grafik:
    df = pd.DataFrame({"Generasi": range(len(hasil.riwayat_terbaik)), "Terbaik": hasil.riwayat_terbaik,
                       "Rata-rata populasi": hasil.riwayat_rata, "Diversitas": hasil.riwayat_diversitas})
    log = st.toggle("Skala logaritma", False)
    panjang = df.melt("Generasi", ["Terbaik", "Rata-rata populasi"], "Seri", "Penalti")
    st.altair_chart(alt.Chart(panjang).mark_line(strokeWidth=2).encode(
        x="Generasi:Q", y=alt.Y("Penalti:Q", scale=alt.Scale(type="symlog" if log else "linear")),
        color=alt.Color("Seri:N", scale=alt.Scale(range=["#f47230", "#257de0"]), legend=alt.Legend(orient="top", title=None)),
        tooltip=["Generasi", "Seri", "Penalti"]).properties(height=360, title="Penalti per generasi (makin kecil makin baik)"),
        width="stretch")
    st.altair_chart(alt.Chart(df).mark_line(color="#6a4ce2", strokeWidth=2).encode(
        x="Generasi:Q", y=alt.Y("Diversitas:Q", title="Diversitas"), tooltip=["Generasi", "Diversitas"])
        .properties(height=200, title="Diversitas populasi"), width="stretch")

# ----------------------------------------------------------------- perbandingan
with t_banding:
    st.write("Menjalankan metode lain pada data, seed, anggaran evaluasi, dan bobot yang sama.")
    if st.button("Bandingkan dengan metode lain"):
        with st.spinner("Menjalankan AG UTS, Hill Climbing, Simulated Annealing, dan Greedy..."):
            st.session_state["banding"] = [
                ag_uts(data, int(seed), anggaran, w), hill_climbing(data, int(seed), anggaran, w=w),
                simulated_annealing(data, int(seed), anggaran, w=w), greedy(data, int(seed), w)]
    if st.session_state.get("banding"):
        st.dataframe(pd.DataFrame([{"Metode": h.metode, "Pelanggaran keras": h.rincian["keras"],
                                    "Penalti lunak": h.rincian["lunak"], "Penalti total": h.penalti,
                                    "Waktu (detik)": round(h.waktu, 2)}
                                   for h in [hasil, *st.session_state["banding"]]]), hide_index=True)
        st.caption("Satu kali run bisa kebetulan. Perbandingan 30 run ada di laporan.")
