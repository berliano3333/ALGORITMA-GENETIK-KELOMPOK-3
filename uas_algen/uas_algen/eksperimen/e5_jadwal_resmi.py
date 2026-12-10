"""E5 - Jadwal resmi TI (49 kelas) diperiksa dengan aturan yang sama, dibandingkan AG UAS (30 run)."""
from dataclasses import replace

from umum import *
from src.ga import jalankan_ga

ASLI = load_data(hanya_jadwal=True)


def menit(j):
    a, b = str(j).split(".")
    return int(a) * 60 + int(b)


def periksa_resmi() -> pd.DataFrame:
    """Bentrok = dua kelas di hari sama yang jamnya beririsan dan berbagi dosen/ruang/mahasiswa."""
    rs = pd.read_csv(AKAR / "data" / "jadwal_resmi.csv", dtype=str)
    rs["id"] = rs["id"].astype(int)
    info = {r.id: r for r in rs.itertuples()}
    out = []
    for i, a in enumerate(ASLI.sesi):
        for b in ASLI.sesi[i + 1:]:
            x, y = info[a.id], info[b.id]
            iris = min(menit(x.jam_selesai), menit(y.jam_selesai)) - max(menit(x.jam_mulai), menit(y.jam_mulai))
            if x.hari != y.hari or iris <= 0:
                continue
            for d in set(a.dosen) & set(b.dosen):
                out.append(("H1 dosen", x.hari, d, a.label, f"{x.jam_mulai}-{x.jam_selesai}", b.label, f"{y.jam_mulai}-{y.jam_selesai}", iris))
            if x.ruang == y.ruang and x.ruang != "PRIVAT":
                out.append(("H2 ruang", x.hari, x.ruang, a.label, f"{x.jam_mulai}-{x.jam_selesai}", b.label, f"{y.jam_mulai}-{y.jam_selesai}", iris))
            kel = set(a.kelompok) & set(b.kelompok)
            if kel and not (a.blok and a.blok == b.blok):
                out.append(("H3 mahasiswa", x.hari, "; ".join(sorted(kel)), a.label, f"{x.jam_mulai}-{x.jam_selesai}", b.label, f"{y.jam_mulai}-{y.jam_selesai}", iris))
    return pd.DataFrame(out, columns=["jenis", "hari", "pihak", "kelas_1", "jam_1", "kelas_2", "jam_2", "menit_beririsan"])


def kerja(seed):
    return baris("AG UAS (49 kelas)", seed, jalankan_ga(ASLI, replace(GAConfig(maks_evaluasi=ANGGARAN), seed=seed)))


if __name__ == "__main__":
    t = periksa_resmi()
    t.to_csv(HASIL / "e5_bentrok_jadwal_resmi.csv", index=False)
    print(t.to_string())
    df = pd.DataFrame(paralel(kerja, SEED_UJI))
    df.to_csv(HASIL / "e5_ag49_mentah.csv", index=False)
    r = ringkas(df)
    r.to_csv(HASIL / "e5_ag49_ringkas.csv", index=False)
    print(r.to_string())
