"""E2 - Ablasi: seberapa besar sumbangan tiap perbaikan operator (30 run per varian)."""
from dataclasses import replace

from scipy.stats import mannwhitneyu
from umum import *
from src.ga import jalankan_ga

PENUH = GAConfig(maks_evaluasi=ANGGARAN)
DASAR = replace(PENUH, crossover="uniform", mutasi="acak", adaptif=False, imigran=0, repair=False)
VARIAN = {
    "Operator UTS": DASAR,
    "Operator UTS + crossover dan mutasi unit": replace(DASAR, crossover="unit", mutasi="unit"),
    "Operator UTS + mutasi adaptif": replace(DASAR, adaptif=True),
    "Operator UTS + random immigrants": replace(DASAR, imigran=PENUH.imigran),
    "Operator UTS + repair": replace(DASAR, repair=True),
    "AG UAS lengkap": PENUH,
    "Lengkap tanpa repair": replace(PENUH, repair=False),
    "Lengkap tanpa crossover dan mutasi unit": replace(PENUH, crossover="uniform", mutasi="acak"),
    "Lengkap tanpa mutasi adaptif": replace(PENUH, adaptif=False),
    "Lengkap tanpa random immigrants": replace(PENUH, imigran=0),
}


def kerja(t):
    nama, seed = t
    return baris(nama, seed, jalankan_ga(DATA, replace(VARIAN[nama], seed=seed)))


if __name__ == "__main__":
    df = pd.DataFrame(paralel(kerja, [(n, s) for n in VARIAN for s in SEED_UJI]))
    df.to_csv(HASIL / "e2_ablasi_mentah.csv", index=False)
    r = ringkas(df)
    acuan = df[df.konfigurasi == "AG UAS lengkap"].penalti
    r["p_vs_lengkap"] = [1.0 if n == "AG UAS lengkap" else
                         mannwhitneyu(acuan, df[df.konfigurasi == n].penalti).pvalue for n in r.konfigurasi]
    r["a12_lengkap_lebih_baik"] = [a12(acuan, df[df.konfigurasi == n].penalti) for n in r.konfigurasi]
    r.to_csv(HASIL / "e2_ablasi_ringkas.csv", index=False)
    print(r.to_string())
