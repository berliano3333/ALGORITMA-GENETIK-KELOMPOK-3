"""Metode pembanding: AG versi UTS, Hill Climbing, Simulated Annealing, dan greedy.

Semua metode dinilai dengan fungsi penalti berbobot yang sama dan memakai perpindahan
"unit" yang sama dengan mutasi AG UAS, sehingga perbedaannya ada pada strategi pencarian.
"""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np

from . import operators as op
from .data_loader import DataJadwal
from .fitness import BOBOT, KERAS, Bobot, komponen, penalti, rincian
from .ga import GAConfig, Hasil, jalankan_ga


def _keras(k, data) -> int:
    c = komponen(k, data)
    return sum(int(c[h][0]) for h in KERAS)


def tetangga(rng, krom: np.ndarray, data: DataJadwal) -> np.ndarray:
    """Tetangga acak: pindah slot satu unit (50%), tukar slot dua unit (25%), atau ganti ruang satu sesi (25%)."""
    baru, R, p = krom.copy(), data.n_ruang, rng.random()
    if p < 0.5:
        ang = data.unit[rng.integers(len(data.unit))]
        baru[ang] = rng.integers(data.n_slot) * R + rng.choice(R, size=len(ang), replace=False)
    elif p < 0.75:
        a, b = (data.unit[i] for i in rng.choice(len(data.unit), 2, replace=False))
        sa, sb = baru[a[0]] // R, baru[b[0]] // R
        baru[a] = sb * R + baru[a] % R
        baru[b] = sa * R + baru[b] % R
    else:
        i = rng.integers(data.n_gen)
        baru[i] = (baru[i] // R) * R + rng.integers(R)
    return baru


def awal_acak(rng, data: DataJadwal) -> np.ndarray:
    return op.mutasi_unit(rng, np.zeros((1, data.n_gen), int), 1.0, data)[0]


class _Pelacak:
    """Mencatat solusi terbaik dan riwayat selama pencarian lokal."""

    def __init__(self, nama, data, w, langkah):
        self.h = Hasil(nama, None, np.inf, {})
        self.data, self.w, self.langkah, self.n, self.t0 = data, w, langkah, 0, time.perf_counter()

    def nilai(self, krom) -> float:
        p = float(penalti(krom, self.data, self.w)[0])
        self.n += 1
        if p < self.h.penalti:
            self.h.kromosom, self.h.penalti = krom.copy(), p
            if self.h.eval_valid is None and _keras(krom, self.data) == 0:
                self.h.eval_valid = self.n
        if self.n % self.langkah == 1:
            self.h.riwayat_terbaik.append(self.h.penalti)
            self.h.riwayat_evaluasi.append(self.n)
        return p

    def lanjut(self, maks_evaluasi, maks_detik) -> bool:
        if self.h.penalti == 0:
            return False
        if maks_detik is not None:
            return time.perf_counter() - self.t0 < maks_detik
        return self.n < maks_evaluasi

    def selesai(self) -> Hasil:
        self.h.riwayat_terbaik.append(self.h.penalti)
        self.h.riwayat_evaluasi.append(self.n)
        self.h.rincian = rincian(self.h.kromosom, self.data, self.w)
        self.h.evaluasi, self.h.waktu = self.n, time.perf_counter() - self.t0
        return self.h


def hill_climbing(data, seed=None, maks_evaluasi=20_000, maks_detik=None, w: Bobot = BOBOT, restart=3000) -> Hasil:
    """Hill climbing stokastik: terima tetangga yang tidak lebih buruk; mulai ulang setelah ``restart`` gagal."""
    rng = np.random.default_rng(seed)
    tr = _Pelacak("Hill Climbing", data, w, 100)
    kini = awal_acak(rng, data)
    p_kini, gagal = tr.nilai(kini), 0
    while tr.lanjut(maks_evaluasi, maks_detik):
        calon = tetangga(rng, kini, data)
        p = tr.nilai(calon)
        gagal = 0 if p < p_kini else gagal + 1
        if p <= p_kini:
            kini, p_kini = calon, p
        if gagal >= restart:
            kini = awal_acak(rng, data)
            p_kini, gagal = tr.nilai(kini), 0
    return tr.selesai()


def simulated_annealing(data, seed=None, maks_evaluasi=20_000, maks_detik=None, w: Bobot = BOBOT,
                        t_awal=5.0, t_akhir=0.1) -> Hasil:
    """Simulated annealing dengan pendinginan geometrik mengikuti sisa anggaran."""
    rng = np.random.default_rng(seed)
    tr = _Pelacak("Simulated Annealing", data, w, 100)
    kini = awal_acak(rng, data)
    p_kini = tr.nilai(kini)
    while tr.lanjut(maks_evaluasi, maks_detik):
        maju = (tr.n / maks_evaluasi if maks_detik is None else (time.perf_counter() - tr.t0) / maks_detik)
        suhu = t_awal * (t_akhir / t_awal) ** min(1.0, maju)
        calon = tetangga(rng, kini, data)
        p = tr.nilai(calon)
        if p <= p_kini or rng.random() < np.exp((p_kini - p) / suhu):
            kini, p_kini = calon, p
    return tr.selesai()


def greedy(data, seed=None, w: Bobot = BOBOT) -> Hasil:
    """Konstruktif: unit dengan konflik terbanyak dijadwalkan lebih dulu di slot termurah."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    krom, aktif = np.zeros(data.n_gen, int), np.zeros(data.n_gen, bool)
    sulit = np.array([data.konflik[u].sum() + data.jumlah_mhs[u].max() / 1000 for u in data.unit])
    for u in np.argsort(-(sulit + rng.random(len(sulit)) * 1e-3)):
        op.pindahkan_unit(rng, krom, int(u), data, aktif)
        aktif[data.unit[u]] = True
    r = rincian(krom, data, w)
    return Hasil("Greedy", krom, r["penalti"], r, [r["penalti"]], [r["penalti"]], [1],
                 evaluasi=1, eval_valid=1 if r["keras"] == 0 else None, waktu=time.perf_counter() - t0)


def ag_uts(data, seed=None, maks_evaluasi=20_000, w: Bobot = BOBOT, berbobot=False, **ubah) -> Hasil:
    """AG versi UTS (turnamen + uniform + mutasi acak, pop 100, pc 0,8, pm 0,05).

    ``berbobot=False``: fitness asli UTS yang hanya melihat kendala keras dan berhenti begitu valid.
    ``berbobot=True`` : operator UTS dengan fitness berbobot UAS.
    """
    bobot = w if berbobot else Bobot(1, 0, 0, 0, 0, 0, 0)
    cfg = GAConfig(pop_size=100, pc=0.8, pm=0.05, crossover="uniform", mutasi="acak", adaptif=False, repair=False, imigran=0,
                   maks_evaluasi=maks_evaluasi, seed=seed, bobot=bobot)
    h = jalankan_ga(data, replace(cfg, **ubah), nama="AG UTS + fitness berbobot" if berbobot else "AG UTS")
    h.rincian = rincian(h.kromosom, data, w)      # dinilai ulang dengan ukuran yang sama
    h.penalti = h.rincian["penalti"]
    return h
