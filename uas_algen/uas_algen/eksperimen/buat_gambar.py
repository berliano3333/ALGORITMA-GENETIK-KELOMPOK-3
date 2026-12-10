"""Membuat semua grafik laporan dari CSV di output/eksperimen/."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import replace
from matplotlib.ticker import ScalarFormatter

from umum import *
from src.ga import jalankan_ga

GBR = AKAR / "output" / "gambar"
GBR.mkdir(exist_ok=True)
BIRU, ORANYE, HIJAU, ABU, TINTA, REDUP = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": TINTA, "axes.labelcolor": REDUP,
                     "xtick.color": REDUP, "ytick.color": REDUP, "axes.edgecolor": "#cfcfcf", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec", "axes.axisbelow": True,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "axes.unicode_minus": False})


def koma(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def g_parameter():
    """Peta panas penalti rata-rata: pm x populasi untuk tiap metode seleksi (dirata-rata atas pc)."""
    df = pd.read_csv(HASIL / "e1_saring_mentah.csv")
    sel = ["turnamen", "ranking", "roulette"]
    tab = {s: df[df.seleksi == s].pivot_table(index="pm", columns="pop_size", values="penalti") for s in sel}
    lo, hi = min(t.values.min() for t in tab.values()), max(t.values.max() for t in tab.values())
    peta = matplotlib.colors.LinearSegmentedColormap.from_list("biru", ["#e4effc", "#257de0", "#0c3566"])
    fig, axs = plt.subplots(1, 3, figsize=(8.2, 2.9), sharey=True, constrained_layout=True)
    for ax, s in zip(axs, sel):
        t = tab[s]
        im = ax.imshow(t.values, cmap=peta, vmin=lo, vmax=hi, aspect="auto")
        ax.set_xticks(range(3), t.columns)
        ax.set_yticks(range(3), [koma(v, 2) for v in t.index])
        ax.set_title(f"Seleksi {s}", fontsize=10)
        ax.set_xlabel("Ukuran populasi")
        ax.grid(False)
        ax.spines[:].set_visible(False)
        for i in range(3):
            for j in range(3):
                v = t.values[i, j]
                ax.text(j, i, koma(v), ha="center", va="center", color="white" if (v - lo) / (hi - lo) > 0.35 else TINTA)
    axs[0].set_ylabel("Probabilitas mutasi")
    fig.colorbar(im, ax=axs, label="Penalti rata-rata", shrink=0.9)
    fig.savefig(GBR / "parameter.png")


def g_konvergensi():
    k = pd.read_csv(HASIL / "e3_konvergensi.csv")
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    gaya = [("AG UTS + fitness berbobot", ABU), ("Simulated Annealing", HIJAU), ("Hill Climbing", ORANYE), ("AG UAS", BIRU)]
    akhir = []
    for n, w in gaya:
        g = k[k.konfigurasi == n].groupby("evaluasi").penalti
        md, q1, q3 = g.median(), g.quantile(.25), g.quantile(.75)
        ax.plot(md.index, md, color=w, lw=2, label=n)
        ax.fill_between(md.index, q1, q3, color=w, alpha=.15, lw=0)
        akhir.append((n, md.iloc[-1]))
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_yticks([10, 20, 50, 100, 200, 500, 1000, 2000])
    ax.minorticks_off()
    ax.set_xlabel("Jumlah evaluasi")
    ax.set_ylabel("Penalti terbaik (skala log)")
    ax.xaxis.set_major_formatter(lambda v, _: f"{int(v):,}".replace(",", "."))
    ax.set_xlim(0, ANGGARAN)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.18))
    geser = {"Hill Climbing": 6, "Simulated Annealing": -6}        # dua angka ini berdekatan
    for n, y in akhir:
        ax.annotate(koma(y, 0 if y == int(y) else 1), (ANGGARAN, y), xytext=(5, geser.get(n, 0)), textcoords="offset points", va="center", color=TINTA)
    fig.savefig(GBR / "konvergensi_metode.png")


def g_sebaran():
    df = pd.read_csv(HASIL / "e3_pembanding_mentah.csv")
    nama = ["AG UAS", "Simulated Annealing (waktu sama)", "Hill Climbing (waktu sama)", "Hill Climbing", "Simulated Annealing", "Greedy"]
    nama = sorted(nama, key=lambda n: -df[df.konfigurasi == n].penalti.mean())
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    rng = np.random.default_rng(0)
    for i, n in enumerate(nama):
        x = df[df.konfigurasi == n].penalti.to_numpy()
        w = BIRU if n == "AG UAS" else ABU
        ax.scatter(x, i + rng.uniform(-.2, .2, len(x)), s=22, color=w, alpha=.55, lw=0)
        ax.plot([x.mean()] * 2, [i - .32, i + .32], color=TINTA, lw=2)
        ax.annotate(koma(x.mean()), (x.mean(), i + .34), ha="center", va="bottom", fontsize=9)
    ax.set_yticks(range(len(nama)), nama)
    ax.tick_params(axis="y", length=0, labelcolor=TINTA)
    ax.set_xlabel("Penalti akhir (titik = satu run, garis = rata-rata)")
    ax.set_ylim(-.6, len(nama) - .2)
    ax.set_xlim(left=0)
    ax.grid(axis="y", visible=False)
    fig.savefig(GBR / "sebaran_metode.png")


def g_run_terbaik():
    e = pd.read_csv(HASIL / "e3_pembanding_mentah.csv").query("konfigurasi == 'AG UAS'")
    seed = int(e.sort_values(["penalti", "seed"]).iloc[0].seed)
    h = jalankan_ga(DATA, replace(GAConfig(maks_evaluasi=ANGGARAN), seed=seed))
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.4, 4.4), sharex=True, gridspec_kw={"height_ratios": [2, 1], "hspace": .14})
    a.plot(h.riwayat_rata, color=ORANYE, lw=1.6, label="Rata-rata populasi")
    a.plot(h.riwayat_terbaik, color=BIRU, lw=2, label="Terbaik")
    a.set_ylabel("Penalti")
    a.set_ylim(bottom=0)
    a.legend(frameon=False)
    b.plot(h.riwayat_diversitas, color="#6a4ce2", lw=1.6)
    b.set_ylabel("Diversitas")
    b.set_ylim(0, 1)
    b.set_xlabel("Generasi")
    fig.align_ylabels()
    fig.savefig(GBR / "run_terbaik.png")
    print("seed terbaik", seed, h.penalti, h.rincian, "generasi", h.generasi)
    from src.export import csv_bytes, excel_bytes
    (AKAR / "output" / "jadwal_terbaik.csv").write_bytes(csv_bytes(h.kromosom, DATA))
    (AKAR / "output" / "jadwal_terbaik.xlsx").write_bytes(excel_bytes(h.kromosom, DATA))


if __name__ == "__main__":
    g_parameter()
    g_konvergensi()
    g_sebaran()
    g_run_terbaik()
