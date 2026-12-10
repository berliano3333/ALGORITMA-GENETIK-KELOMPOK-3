"""E3 - AG UAS vs AG UTS, Hill Climbing, Simulated Annealing, dan greedy (30 run),
pada anggaran evaluasi sama dan (untuk HC & SA) pada waktu komputasi sama."""
from dataclasses import replace

from scipy.stats import mannwhitneyu
from umum import *
from src.ga import jalankan_ga
from src.pembanding import ag_uts, greedy, hill_climbing, simulated_annealing

METODE = {
    "AG UAS": lambda s, t: jalankan_ga(DATA, replace(GAConfig(maks_evaluasi=ANGGARAN), seed=s)),
    "AG UTS": lambda s, t: ag_uts(DATA, s, ANGGARAN),
    "AG UTS + fitness berbobot": lambda s, t: ag_uts(DATA, s, ANGGARAN, berbobot=True),
    "Hill Climbing": lambda s, t: hill_climbing(DATA, s, ANGGARAN),
    "Simulated Annealing": lambda s, t: simulated_annealing(DATA, s, ANGGARAN),
    "Greedy": lambda s, t: greedy(DATA, s),
    "Hill Climbing (waktu sama)": lambda s, t: hill_climbing(DATA, s, maks_detik=t),
    "Simulated Annealing (waktu sama)": lambda s, t: simulated_annealing(DATA, s, maks_detik=t),
}


def kerja(a):
    nama, seed, t = a
    h = METODE[nama](seed, t)
    return baris(nama, seed, h), (h.riwayat_evaluasi, h.riwayat_terbaik, h.riwayat_rata, h.riwayat_diversitas)


if __name__ == "__main__":
    keluar = paralel(kerja, [("AG UAS", s, None) for s in SEED_UJI])
    t_ag = float(np.mean([b["waktu"] for b, _ in keluar]))
    print("waktu rata-rata AG UAS", t_ag)
    keluar += paralel(kerja, [(n, s, t_ag) for n in METODE if n != "AG UAS" for s in SEED_UJI])
    df = pd.DataFrame([b for b, _ in keluar])
    df.to_csv(HASIL / "e3_pembanding_mentah.csv", index=False)

    # riwayat konvergensi disamakan ke kisi evaluasi yang sama
    kisi = np.arange(200, ANGGARAN + 1, 200)
    kurva = []
    for b, (ev, tb, *_r) in keluar:
        if "waktu sama" in b["konfigurasi"] or b["konfigurasi"] in ("Greedy", "AG UTS"):
            continue
        y = np.array(tb)[np.clip(np.searchsorted(ev, kisi, side="right") - 1, 0, None)]
        kurva.append(pd.DataFrame({"konfigurasi": b["konfigurasi"], "seed": b["seed"], "evaluasi": kisi, "penalti": y}))
    pd.concat(kurva).to_csv(HASIL / "e3_konvergensi.csv", index=False)

    r = ringkas(df)
    acuan = df[df.konfigurasi == "AG UAS"].penalti
    lain = [n for n in r.konfigurasi if n != "AG UAS"]
    p = np.array([mannwhitneyu(acuan, df[df.konfigurasi == n].penalti).pvalue for n in lain])
    urut, holm, maks = np.argsort(p), np.empty(len(p)), 0.0       # koreksi Holm
    for k, i in enumerate(urut):
        maks = max(maks, min(1.0, p[i] * (len(p) - k)))
        holm[i] = maks
    uji = pd.DataFrame({"konfigurasi": lain, "p": p, "p_holm": holm,
                        "a12": [a12(acuan, df[df.konfigurasi == n].penalti) for n in lain]})
    r.merge(uji, how="left").to_csv(HASIL / "e3_pembanding_ringkas.csv", index=False)
    print(r.merge(uji, how="left").to_string())
