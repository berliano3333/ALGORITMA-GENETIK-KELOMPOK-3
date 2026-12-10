"""Loop evolusi Algoritma Genetika versi UAS."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import operators as op
from .data_loader import DataJadwal
from .fitness import BOBOT, Bobot, KERAS, komponen, penalti, rincian


@dataclass(frozen=True)
class GAConfig:
    pop_size: int = 100
    maks_evaluasi: int = 20_000        # anggaran = jumlah jadwal yang dinilai (adil antar ukuran populasi)
    pc: float = 0.8
    pm: float = 0.01
    n_elite: int = 2
    k_turnamen: int = 3
    seleksi: str = "turnamen"          # turnamen | roulette | ranking
    crossover: str = "unit"            # satu_titik | uniform | unit
    mutasi: str = "unit"               # acak | unit
    adaptif: bool = True               # mutasi adaptif
    repair: bool = True                # repair operator
    p_repair: float = 1.0
    imigran: float = 0.1               # proporsi random immigrants saat stagnan (0 = mati)
    stagnan_imigran: int = 15
    seed: int | None = None
    bobot: Bobot = BOBOT


@dataclass
class Hasil:
    """Hasil satu run (dipakai bersama oleh AG maupun metode pembanding)."""

    metode: str
    kromosom: np.ndarray
    penalti: float
    rincian: dict
    riwayat_terbaik: list[float] = field(default_factory=list)
    riwayat_rata: list[float] = field(default_factory=list)
    riwayat_evaluasi: list[int] = field(default_factory=list)
    riwayat_diversitas: list[float] = field(default_factory=list)
    evaluasi: int = 0
    eval_valid: int | None = None      # jumlah evaluasi saat jadwal tanpa bentrok pertama ditemukan
    gen_valid: int | None = None
    generasi: int = 0
    waktu: float = 0.0

    @property
    def fitness(self) -> float:
        return 1.0 / (1.0 + self.penalti)

    @property
    def valid(self) -> bool:
        return self.rincian["keras"] == 0


def jalankan_ga(data: DataJadwal, cfg: GAConfig = GAConfig(), callback=None, nama: str = "AG UAS") -> Hasil:
    """Jalankan AG sampai anggaran evaluasi habis (atau penalti 0). Keacakan dari satu seed."""
    rng = np.random.default_rng(cfg.seed)
    w = cfg.bobot
    t0 = time.perf_counter()

    def perbaiki(p):
        return op.repair(rng, p, data, cfg.p_repair) if cfg.repair else p

    pop = perbaiki(op.inisialisasi(rng, cfg.pop_size, data))
    pen = penalti(pop, data, w)
    n_eval = cfg.pop_size
    terbaik, pen_terbaik = pop[0].copy(), np.inf
    h = Hasil(nama, terbaik, np.inf, {})
    stagnan, gen = 0, 0

    while True:
        i = int(np.argmin(pen))
        if pen[i] < pen_terbaik:
            terbaik, pen_terbaik, stagnan = pop[i].copy(), float(pen[i]), 0
            if h.eval_valid is None:
                k = komponen(terbaik, data)
                if sum(int(k[x][0]) for x in KERAS) == 0:
                    h.eval_valid, h.gen_valid = n_eval, gen
        else:
            stagnan += 1
        h.riwayat_terbaik.append(pen_terbaik)
        h.riwayat_rata.append(float(pen.mean()))
        h.riwayat_evaluasi.append(n_eval)
        h.riwayat_diversitas.append(op.diversitas(pop))
        if callback:
            callback(h, n_eval, cfg.maks_evaluasi)
        n_anak = cfg.pop_size - cfg.n_elite
        if pen_terbaik == 0 or n_eval + n_anak > cfg.maks_evaluasi:
            break

        gen += 1
        fit = 1.0 / (1.0 + pen)
        elit = op.elitisme(pop, fit, cfg.n_elite)
        induk = op.seleksi(cfg.seleksi, rng, pop, fit, n_anak + n_anak % 2, cfg.k_turnamen)
        anak = op.crossover(cfg.crossover, rng, induk, cfg.pc, data)[:n_anak]
        pm = op.pm_adaptif(cfg.pm, stagnan) if cfg.adaptif else cfg.pm
        anak = (op.mutasi_unit if cfg.mutasi == "unit" else op.mutasi_acak)(rng, anak, pm, data)
        if cfg.imigran > 0 and stagnan > 0 and stagnan % cfg.stagnan_imigran == 0:
            m = int(cfg.imigran * n_anak)
            anak[-m:] = op.inisialisasi(rng, m, data)     # individu baru menggantikan sebagian anak
        anak = perbaiki(anak)
        pop = np.vstack([elit, anak])
        pen = np.concatenate([np.sort(pen, kind="stable")[: cfg.n_elite], penalti(anak, data, w)])
        n_eval += n_anak

    h.kromosom, h.penalti, h.rincian = terbaik, pen_terbaik, rincian(terbaik, data, w)
    h.evaluasi, h.generasi, h.waktu = n_eval, gen, time.perf_counter() - t0
    return h
