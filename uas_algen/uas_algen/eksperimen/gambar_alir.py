"""Diagram alir AG UAS. Kotak oranye = bagian baru dibanding UTS."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

fig, ax = plt.subplots(figsize=(8.2, 5.4))
L, T = 2.5, .62
X = [0, 3.35, 6.7]
def kotak(x, y, teks, baru=False):
    ax.add_patch(FancyBboxPatch((x - L/2, y - T/2), L, T, boxstyle="round,pad=0,rounding_size=.12", lw=1.4,
                 fc="#fdeee5" if baru else "#eef4fc", ec="#f47230" if baru else "#257de0"))
    ax.text(x, y, teks, ha="center", va="center", fontsize=9.5, color="#191919", linespacing=1.05)
def panah(a, b, teks=None, dx=0, dy=0):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.3, shrinkA=0, shrinkB=0))
    if teks: ax.text((a[0]+b[0])/2+dx, (a[1]+b[1])/2+dy, teks, fontsize=9.5, color="#333", ha="center", va="center")
y = [5, 4, 3, 2, .75, -.5]
kotak(0, y[0], "Muat dan validasi data")
kotak(0, y[1], "Populasi awal acak")
kotak(0, y[2], "Repair populasi awal", True)
kotak(0, y[3], "Hitung penalti\ndan fitness berbobot", True)
ax.add_patch(Polygon([(0, y[4]+.55), (1.45, y[4]), (0, y[4]-.55), (-1.45, y[4])], fc="#eef4fc", ec="#257de0", lw=1.4))
ax.text(0, y[4], "Anggaran habis\natau penalti 0?", ha="center", va="center", fontsize=9.5)
kotak(0, y[5]-.2, "Verifikasi dan ekspor\njadwal terbaik")
kotak(X[1], y[4], "Elitisme 2 individu,\nseleksi induk")
kotak(X[2], y[4], "Crossover unit", True)
kotak(X[2], y[3], "Mutasi unit adaptif,\nimigran saat stagnan", True)
kotak(X[1], y[3], "Repair anak\nyang bentrok", True)
for i in range(3): panah((0, y[i]-T/2), (0, y[i+1]+T/2))
panah((0, y[3]-T/2), (0, y[4]+.55))
panah((0, y[4]-.55), (0, y[5]-.2+T/2), "ya", .25)
panah((1.45, y[4]), (X[1]-L/2, y[4]), "tidak", 0, .18)
panah((X[1]+L/2, y[4]), (X[2]-L/2, y[4]))
panah((X[2], y[4]+T/2), (X[2], y[3]-T/2))
panah((X[2]-L/2, y[3]), (X[1]+L/2, y[3]))
panah((X[1]-L/2, y[3]), (L/2, y[3]))
ax.add_patch(FancyBboxPatch((X[1]-.4, 4.55), .35, .22, boxstyle="round,pad=0,rounding_size=.05", fc="#fdeee5", ec="#f47230"))
ax.text(X[1]+.1, 4.66, "Baru pada tahap UAS", va="center", fontsize=9.5)
ax.set_xlim(-1.6, 8.1); ax.set_ylim(-1.1, 5.4); ax.set_aspect("equal"); ax.axis("off")
fig.savefig(Path(__file__).resolve().parent.parent / "output" / "gambar" / "diagram_alir.png", dpi=200, bbox_inches="tight")
