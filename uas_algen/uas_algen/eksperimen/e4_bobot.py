"""E4 - Pengaruh bobot kendala keras, dengan dan tanpa repair (30 run)."""
from dataclasses import replace

from umum import *
from src.fitness import Bobot, rincian
from src.ga import jalankan_ga


def kerja(t):
    bobot, rep, seed = t
    h = jalankan_ga(DATA, replace(GAConfig(maks_evaluasi=ANGGARAN), seed=seed, repair=rep, bobot=Bobot(keras=bobot)))
    h.rincian = rincian(h.kromosom, DATA)
    h.penalti = h.rincian["penalti"]
    return baris(f"{'dengan' if rep else 'tanpa'} repair, W={bobot}", seed, h, bobot=bobot, pakai_repair=rep)


if __name__ == "__main__":
    df = pd.DataFrame(paralel(kerja, [(w, r, s) for r in (False, True) for w in (1, 2, 5, 10, 100, 1000) for s in SEED_UJI]))
    df.to_csv(HASIL / "e4_bobot_mentah.csv", index=False)
    r = ringkas(df, ["konfigurasi", "bobot", "pakai_repair"])
    r.to_csv(HASIL / "e4_bobot_ringkas.csv", index=False)
    print(r.to_string())
