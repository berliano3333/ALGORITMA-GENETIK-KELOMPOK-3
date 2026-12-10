"""E1 - Penyetelan parameter: faktorial penuh pop x pc x pm x seleksi (81 konfigurasi x 10 run),
lalu 3 konfigurasi teratas diuji ulang 30 run dengan seed baru."""
from dataclasses import replace
from itertools import product

from umum import *
from src.ga import jalankan_ga

FAKTOR = {"pop_size": (50, 100, 200), "pc": (0.6, 0.8, 0.9), "pm": (0.01, 0.05, 0.1),
          "seleksi": ("turnamen", "roulette", "ranking")}


def kerja(t):
    param, seed = t
    h = jalankan_ga(DATA, replace(GAConfig(maks_evaluasi=ANGGARAN), seed=seed, **param))
    nama = f"{param['seleksi']} | pop {param['pop_size']} | pc {param['pc']} | pm {param['pm']}"
    return baris(nama, seed, h, **param)


if __name__ == "__main__":
    semua = [dict(zip(FAKTOR, v)) for v in product(*FAKTOR.values())]
    df = pd.DataFrame(paralel(kerja, [(p, s) for p in semua for s in SEED_SARING]))
    df.to_csv(HASIL / "e1_saring_mentah.csv", index=False)
    kol = ["konfigurasi", *FAKTOR]
    r = ringkas(df, kol).sort_values(["penalti_rata", "penalti_sd"])
    r.to_csv(HASIL / "e1_saring_ringkas.csv", index=False)
    utama = [df.groupby(f)["penalti"].agg(["mean", "std"]).reset_index().rename(columns={f: "taraf"}).assign(faktor=f)
             for f in FAKTOR]
    pd.concat(utama).to_csv(HASIL / "e1_efek_utama.csv", index=False)

    top = r.head(3)[list(FAKTOR)].to_dict("records")
    df2 = pd.DataFrame(paralel(kerja, [(p, s) for p in top for s in SEED_UJI]))
    df2.to_csv(HASIL / "e1_uji30_mentah.csv", index=False)
    r2 = ringkas(df2, kol).sort_values(["penalti_rata", "penalti_sd"])
    r2.to_csv(HASIL / "e1_uji30_ringkas.csv", index=False)
    print(r.head(10).to_string(), "\n", r2.to_string())
