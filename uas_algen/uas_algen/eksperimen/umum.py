"""Fungsi bersama untuk seluruh skrip eksperimen."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")      # agar waktu tiap proses sebanding

import sys
from multiprocessing import Pool
from pathlib import Path

AKAR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AKAR))

import numpy as np
import pandas as pd

from src.data_loader import load_data
from src.ga import GAConfig

HASIL = AKAR / "output" / "eksperimen"
HASIL.mkdir(parents=True, exist_ok=True)
DATA = load_data()

SEED_SARING = range(1, 11)          # 10 run penyaringan parameter
SEED_UJI = range(1001, 1031)        # 30 run uji akhir, seed berbeda dari penyaringan
ANGGARAN = 20_000                   # evaluasi per run


def baris(nama, seed, h, **lain) -> dict:
    return {"konfigurasi": nama, "seed": seed, **lain, "penalti": h.penalti, **h.rincian,
            "valid": h.valid, "eval_valid": h.eval_valid, "gen_valid": h.gen_valid,
            "generasi": h.generasi, "evaluasi": h.evaluasi, "waktu": round(h.waktu, 4)}


def paralel(fungsi, tugas, proses=None):
    with Pool(proses or os.cpu_count()) as p:
        return p.map(fungsi, tugas, chunksize=1)


def ringkas(df: pd.DataFrame, kunci="konfigurasi") -> pd.DataFrame:
    """Rata-rata, simpangan baku, min, maks penalti; persen valid; waktu rata-rata."""
    r = df.groupby(kunci, sort=False).agg(
        run=("penalti", "size"), penalti_rata=("penalti", "mean"), penalti_sd=("penalti", "std"),
        penalti_min=("penalti", "min"), penalti_median=("penalti", "median"), penalti_maks=("penalti", "max"),
        persen_valid=("valid", lambda v: 100 * v.mean()), keras_rata=("keras", "mean"),
        lunak_rata=("lunak", "mean"), waktu_rata=("waktu", "mean"), waktu_sd=("waktu", "std"),
        evaluasi_rata=("evaluasi", "mean"))
    return r.reset_index()


def a12(x, y) -> float:
    """Ukuran efek Vargha-Delaney: peluang x lebih kecil (lebih baik) dari y."""
    x, y = np.asarray(x)[:, None], np.asarray(y)[None, :]
    return float((x < y).mean() + 0.5 * (x == y).mean())
