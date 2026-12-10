"""Fungsi fitness berbobot: kendala keras (H1-H5) + kendala lunak (S1-S6).

    penalti = W_KERAS * (H1+H2+H3+H4+H5) + w1*S1 + w2*S2 + ... + w6*S6
    fitness = 1 / (1 + penalti)

Semua fungsi menerima populasi 2-D ``(P, N)`` maupun satu kromosom 1-D.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data_loader import DataJadwal


@dataclass(frozen=True)
class Bobot:
    keras: float = 100.0
    s1: float = 2.0   # dosen mengajar di luar hari preferensinya
    s2: float = 2.0   # jeda kosong mahasiswa di antara dua kuliah
    s3: float = 1.0   # mahasiswa lebih dari 2 sesi sehari
    s4: float = 1.0   # dosen lebih dari 2 sesi sehari
    s5: float = 1.0   # kelas sore (14.30-17.00)
    s6: float = 1.0   # kelas kecil memakai ruang besar


KERAS = ("H1", "H2", "H3", "H4", "H5")
LUNAK = ("S1", "S2", "S3", "S4", "S5", "S6")
BOBOT = Bobot()


def komponen(pop: np.ndarray, data: DataJadwal) -> dict[str, np.ndarray]:
    """Hitung jumlah pelanggaran tiap kendala untuk seluruh individu."""
    pop = np.atleast_2d(pop)
    P, N = pop.shape
    slot, ruang = pop // data.n_ruang, pop % data.n_ruang
    idx = np.arange(N)

    def sama(arr, pairs):
        return (arr[:, pairs[:, 0]] == arr[:, pairs[:, 1]]).sum(1)

    k = {
        "H1": sama(slot, data.pairs_dosen),                 # dosen bentrok
        "H2": sama(pop, data.pairs_all),                    # gen sama = slot & ruang sama
        "H3": sama(slot, data.pairs_kelompok),              # mahasiswa bentrok
        "H4": data.tabel_h4[idx, ruang].sum(1),             # kapasitas kurang
        "H5": len(data.pairs_paralel) - sama(slot, data.pairs_paralel),  # A/B tidak paralel
        "S1": data.tabel_s1[idx, slot].sum(1),
        "S5": data.slot_sore[slot].sum(1),
        "S6": data.tabel_s6[idx, ruang].sum(1),
    }
    # S2-S4: tandai sesi terisi tiap (individu, peserta, hari, sesi) lalu baca tabel pola harian
    G, H, M = len(data.nama_kelompok), data.n_hari, data.n_sesi_hari
    isi = np.zeros((P, G + len(data.nama_dosen), H * M), bool)
    isi[np.arange(P)[:, None], data.angg_peserta[None, :], data.sel_slot[slot[:, data.angg_sesi]]] = True
    pola = isi.reshape(P, -1, H, M) @ (1 << np.arange(M))
    k["S2"] = data.pola_jeda[pola[:, :G]].sum((1, 2))
    k["S3"] = data.pola_padat[pola[:, :G]].sum((1, 2))
    k["S4"] = data.pola_padat[pola[:, G:]].sum((1, 2))
    return k


def _lunak(k: dict, w: Bobot):
    return w.s1 * k["S1"] + w.s2 * k["S2"] + w.s3 * k["S3"] + w.s4 * k["S4"] + w.s5 * k["S5"] + w.s6 * k["S6"]


def penalti(pop: np.ndarray, data: DataJadwal, w: Bobot = BOBOT) -> np.ndarray:
    k = komponen(pop, data)
    return w.keras * sum(k[h] for h in KERAS) + _lunak(k, w)


def fitness(pop: np.ndarray, data: DataJadwal, w: Bobot = BOBOT) -> np.ndarray:
    return 1.0 / (1.0 + penalti(pop, data, w))


def rincian(kromosom: np.ndarray, data: DataJadwal, w: Bobot = BOBOT) -> dict:
    """Ringkasan satu jadwal: tiap komponen, total keras, penalti lunak, dan penalti total."""
    k = {n: int(v[0]) for n, v in komponen(kromosom, data).items()}
    hasil = {n: k[n] for n in KERAS + LUNAK}
    hasil["keras"] = sum(k[h] for h in KERAS)
    hasil["lunak"] = _lunak(k, w)
    hasil["penalti"] = w.keras * hasil["keras"] + hasil["lunak"]
    return hasil
