"""E1b - pm terbaik pada E1 berada di tepi bawah (0,01), jadi nilai di sekitarnya ikut diuji (30 run)."""
from dataclasses import replace

from umum import *
from src.ga import jalankan_ga


def kerja(t):
    pm, seed = t
    return baris(f"pm {pm}", seed, jalankan_ga(DATA, replace(GAConfig(maks_evaluasi=ANGGARAN), seed=seed, pm=pm)), pm=pm)


if __name__ == "__main__":
    df = pd.DataFrame(paralel(kerja, [(p, s) for p in (0.0025, 0.005, 0.01, 0.02) for s in SEED_UJI]))
    df.to_csv(HASIL / "e1b_mentah.csv", index=False)
    r = ringkas(df, ["konfigurasi", "pm"])
    r.to_csv(HASIL / "e1b_ringkas.csv", index=False)
    print(r.to_string())
