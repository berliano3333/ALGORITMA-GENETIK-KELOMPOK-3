"""Operator genetika, seluruhnya ditulis sendiri (tanpa DEAP/PyGAD).

Operator UTS (roulette, turnamen, satu titik, uniform, mutasi acak, elitisme) dipertahankan;
operator baru untuk UAS: seleksi ranking, crossover & mutasi berbasis unit, mutasi adaptif,
repair, dan random immigrants. Operator bekerja pada seluruh populasi sekaligus.
"""
from __future__ import annotations

import numpy as np

from .data_loader import DataJadwal


# ------------------------------------------------------------------ inisialisasi
def inisialisasi(rng, pop_size: int, data: DataJadwal) -> np.ndarray:
    return rng.integers(0, data.max_gen + 1, size=(pop_size, data.n_gen))


# ---------------------------------------------------------------------- seleksi
def seleksi(metode: str, rng, pop, fit, n: int, k: int = 3) -> np.ndarray:
    """Kembalikan salinan ``n`` induk terpilih."""
    P = len(pop)
    if metode == "turnamen":
        kand = rng.integers(0, P, size=(n, k))
        idx = kand[np.arange(n), np.argmax(fit[kand], 1)]
    elif metode == "roulette":
        idx = rng.choice(P, size=n, p=fit / fit.sum())
    elif metode == "ranking":                       # peluang linear terhadap peringkat
        bobot = np.empty(P)
        bobot[np.argsort(fit, kind="stable")] = np.arange(1, P + 1)
        idx = rng.choice(P, size=n, p=bobot / bobot.sum())
    else:
        raise ValueError(f"Metode seleksi tidak dikenal: {metode}")
    return pop[idx].copy()


# -------------------------------------------------------------------- crossover
def crossover(metode: str, rng, induk: np.ndarray, pc: float, data: DataJadwal) -> np.ndarray:
    """Kawinkan induk berurutan (0-1, 2-3, ...). ``len(induk)`` harus genap."""
    a, b = induk[0::2], induk[1::2]
    n, N = a.shape
    if metode == "satu_titik":
        titik = rng.integers(1, N, size=(n, 1))
        tukar = np.arange(N)[None, :] >= titik
    elif metode == "uniform":
        tukar = rng.random((n, N)) < 0.5
    elif metode == "unit":                          # domain: kelas A & B selalu diwariskan bersama
        tukar = (rng.random((n, len(data.unit))) < 0.5)[:, data.unit_id]
    else:
        raise ValueError(f"Metode crossover tidak dikenal: {metode}")
    tukar &= rng.random((n, 1)) < pc
    anak = np.empty_like(induk)
    anak[0::2] = np.where(tukar, b, a)
    anak[1::2] = np.where(tukar, a, b)
    return anak


# ----------------------------------------------------------------------- mutasi
def mutasi_acak(rng, pop, pm: float, data: DataJadwal) -> np.ndarray:
    """Mutasi UTS: tiap gen berpeluang ``pm`` diganti nilai acak."""
    baru = rng.integers(0, data.max_gen + 1, size=pop.shape)
    return np.where(rng.random(pop.shape) < pm, baru, pop)


def mutasi_unit(rng, pop, pm: float, data: DataJadwal) -> np.ndarray:
    """Mutasi domain: satu unit (kelas A+B) pindah bersama ke satu slot acak; ruang tiap kelas acak."""
    P, U = len(pop), len(data.unit)
    kena = (rng.random((P, U)) < pm)[:, data.unit_id]
    slot = rng.integers(0, data.n_slot, size=(P, U))[:, data.unit_id]
    ruang = rng.integers(0, data.n_ruang, size=pop.shape)
    return np.where(kena, slot * data.n_ruang + ruang, pop)


def pm_adaptif(pm0: float, stagnan: int, batas: int = 10, faktor: float = 3.0) -> float:
    """Laju mutasi naik linear dari pm0 ke faktor*pm0 selama penalti terbaik tidak membaik."""
    return pm0 * (1 + (faktor - 1) * min(1.0, stagnan / batas))


# ------------------------------------------------------------------------ repair
def gen_bermasalah(pop: np.ndarray, data: DataJadwal) -> np.ndarray:
    """Matriks boolean (P, N): gen yang terlibat pelanggaran kendala keras H1-H5."""
    slot, ruang = pop // data.n_ruang, pop % data.n_ruang
    buruk = data.tabel_h4[np.arange(pop.shape[1]), ruang] > 0                     # H4
    for pairs, arr, sama in ((data.pairs_dosen, slot, True), (data.pairs_kelompok, slot, True),
                             (data.pairs_all, pop, True), (data.pairs_paralel, slot, False)):
        kena = (arr[:, pairs[:, 0]] == arr[:, pairs[:, 1]]) == sama               # H1, H3, H2, H5
        p, j = np.nonzero(kena)
        buruk[p, pairs[j, 0]] = True
        buruk[p, pairs[j, 1]] = True
    return buruk


def unit_bentrok(krom: np.ndarray, u: int, data: DataJadwal) -> bool:
    """Apakah unit ``u`` masih melanggar kendala keras?"""
    slot = krom // data.n_ruang
    ang = data.unit[u]
    for a in ang:
        if slot[a] != slot[ang[0]] or data.tabel_h4[a, krom[a] % data.n_ruang]:
            return True
        if data.konflik[a, slot == slot[a]].any() or np.count_nonzero(krom == krom[a]) > 1:
            return True
    return False


def pindahkan_unit(rng, krom: np.ndarray, u: int, data: DataJadwal, aktif: np.ndarray | None = None) -> None:
    """Pindahkan unit ``u`` (in-place) ke slot dan ruang dengan bentrok paling sedikit.

    Kriteria slot : bentrok dosen/mahasiswa, ketersediaan ruang, lalu S1 & S5, seri dipecah acak.
    Kriteria ruang: muat dan kosong, lalu S6, seri dipecah acak.
    ``aktif`` menandai sesi yang sudah dijadwalkan (dipakai algoritma greedy).
    """
    ang, R = data.unit[u], data.n_ruang
    luar = np.ones(len(krom), bool) if aktif is None else aktif.copy()
    luar[ang] = False
    slot_luar = krom[luar] // R
    biaya = sum(np.bincount(slot_luar, weights=data.konflik[a, luar], minlength=data.n_slot) for a in ang) * 100.0
    bebas = np.ones(data.n_slot * R, bool)
    bebas[krom[luar]] = False
    bebas = bebas.reshape(data.n_slot, R)
    for a in ang:
        biaya += 100.0 * ~(bebas & (data.tabel_h4[a] == 0)).any(1)
    biaya += 2 * data.tabel_s1[ang].sum(0) + len(ang) * data.slot_sore + rng.random(data.n_slot)
    s = int(np.argmin(biaya))
    kosong = bebas[s].copy()
    for a in sorted(ang, key=lambda i: -data.jumlah_mhs[i]):   # kelas terbesar memilih ruang dulu
        nilai = 100.0 * data.tabel_h4[a] + 100.0 * ~kosong + data.tabel_s6[a] + rng.random(R)
        r = int(np.argmin(nilai))
        kosong[r] = False
        krom[a] = s * R + r


def repair(rng, pop: np.ndarray, data: DataJadwal, peluang: float = 1.0) -> np.ndarray:
    """Perbaiki individu yang bentrok (masing-masing dengan ``peluang``) unit demi unit."""
    hasil = pop.copy()
    buruk = gen_bermasalah(hasil, data)
    pilih = buruk.any(1) & (rng.random(len(pop)) < peluang)
    for i in np.nonzero(pilih)[0]:
        for u in rng.permutation(np.unique(data.unit_id[buruk[i]])):
            if unit_bentrok(hasil[i], u, data):      # mungkin sudah beres oleh perpindahan sebelumnya
                pindahkan_unit(rng, hasil[i], u, data)
    return hasil


# --------------------------------------------------------- elitisme & diversitas
def elitisme(pop, fit, n: int) -> np.ndarray:
    return pop[np.argsort(-fit, kind="stable")[:n]].copy()


def diversitas(pop: np.ndarray) -> float:
    """Rata-rata proporsi gen yang berbeda dari individu modus (0 = seragam)."""
    modus = np.array([np.bincount(k).argmax() for k in pop.T])
    return float((pop != modus).mean())
