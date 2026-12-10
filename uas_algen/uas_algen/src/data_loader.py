"""Pemuatan dan validasi data penjadwalan.

Perubahan dari versi UTS:
- satu sesi boleh diampu lebih dari satu dosen (tim dosen) dan diikuti lebih dari satu
  kelompok mahasiswa (kelas gabungan); keduanya ditulis di CSV dengan pemisah ";"
- kolom ``paralel``  : sesi dengan nilai sama harus berada pada slot yang sama (H5)
- kolom ``blok``     : sesi pilihan (mis. AGAMA) yang pesertanya berbeda, jadi boleh bersamaan
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

KOLOM_MATKUL = ["id", "kode", "matkul", "kelas", "jenis", "semester", "sks", "dosen", "kelompok", "jumlah_mhs"]
KOLOM_RUANG = ["id_ruang", "nama_ruang", "kapasitas"]
KOLOM_SLOT = ["id_slot", "hari", "sesi", "jam_mulai", "jam_selesai"]


JAM_SORE = 14.30          # slot yang mulai pukul 14.30 ke atas dianggap kelas sore (S5)
MAKS_SESI_HARIAN = 2      # lebih dari 2 sesi (5 jam) sehari dianggap padat (S3, S4)


@dataclass(frozen=True)
class Sesi:
    """Satu sesi kuliah = satu gen kromosom."""

    idx: int
    id: int
    kode: str
    matkul: str
    kelas: str
    jenis: str
    semester: int
    dosen: tuple[str, ...]
    kelompok: tuple[str, ...]
    jumlah_mhs: int
    paralel: str
    blok: str

    @property
    def label(self) -> str:
        return self.matkul if self.kelas == "-" else f"{self.matkul} ({self.kelas})"


@dataclass
class DataJadwal:
    """Data masukan tervalidasi + struktur bantu agar fitness bisa dihitung cepat."""

    sesi: list[Sesi]
    ruang: pd.DataFrame
    slot: pd.DataFrame
    pref_dosen: dict[str, set[int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n, s, r = len(self.sesi), len(self.slot), len(self.ruang)
        self.n_gen, self.n_slot, self.n_ruang = n, s, r
        self.max_gen = s * r - 1                       # nilai gen terbesar (inklusif)
        self.kapasitas = self.ruang["kapasitas"].to_numpy(int)
        self.jumlah_mhs = np.array([x.jumlah_mhs for x in self.sesi], int)

        # --- waktu: setiap slot dipetakan ke sel (hari, urutan sesi) ---
        nama_hari = list(dict.fromkeys(self.slot["hari"]))
        self.n_hari = len(nama_hari)
        self.n_sesi_hari = int(self.slot["sesi"].max())
        hari_id = self.slot["hari"].map(nama_hari.index).to_numpy(int)
        self.slot_hari = hari_id
        self.sel_slot = hari_id * self.n_sesi_hari + self.slot["sesi"].to_numpy(int) - 1

        # --- pasangan sesi yang tidak boleh bersamaan ---
        pd_, pk = [], []
        for i in range(n):
            for j in range(i + 1, n):
                a, b = self.sesi[i], self.sesi[j]
                if set(a.dosen) & set(b.dosen):
                    pd_.append((i, j))
                if set(a.kelompok) & set(b.kelompok) and not (a.blok and a.blok == b.blok):
                    pk.append((i, j))
        self.pairs_dosen = np.array(pd_, int).reshape(-1, 2)
        self.pairs_kelompok = np.array(pk, int).reshape(-1, 2)
        self.pairs_all = np.column_stack(np.triu_indices(n, k=1))
        # matriks konflik[i, j] = jumlah kendala (H1 dan/atau H3) yang dilanggar bila i, j satu slot
        self.konflik = np.zeros((n, n))
        for pairs in (self.pairs_dosen, self.pairs_kelompok):
            self.konflik[pairs[:, 0], pairs[:, 1]] += 1
            self.konflik[pairs[:, 1], pairs[:, 0]] += 1

        # --- unit: pasangan kelas paralel dianggap satu kesatuan, sisanya unit tunggal ---
        per: dict[str, list[int]] = {}
        for x in self.sesi:
            per.setdefault(x.paralel or f"_{x.idx}", []).append(x.idx)
        self.unit = [np.array(u, int) for u in per.values()]
        self.unit_id = np.zeros(n, int)
        for u, anggota in enumerate(self.unit):
            self.unit_id[anggota] = u
        self.pairs_paralel = np.array(
            [(u[0], v) for u in self.unit for v in u[1:]], int).reshape(-1, 2)

        # --- tabel biaya per sesi ---
        kap, mhs = self.kapasitas, self.jumlah_mhs
        self.tabel_h4 = (kap[None, :] < mhs[:, None]).astype(int)                   # [sesi, ruang]
        cukup = np.where(kap[None, :] >= mhs[:, None], kap[None, :], 10**9).min(1)  # ruang terkecil yang muat
        self.tabel_s6 = ((kap[None, :] > 2 * mhs[:, None]) & (kap[None, :] > cukup[:, None])).astype(int)
        sore = self.slot["jam_mulai"].str.replace(":", ".").astype(float).to_numpy() >= JAM_SORE
        self.slot_sore = sore.astype(int)                                            # [slot]
        self.tabel_s1 = np.zeros((n, s), int)                                        # [sesi, slot]
        for x in self.sesi:
            for d in x.dosen:
                for sl in self.pref_dosen.get(d, ()):
                    self.tabel_s1[x.idx, sl] += 1

        # --- keanggotaan (kelompok, sesi) untuk S2 & S3, lalu (dosen, sesi) untuk S4 ---
        # kelompok dan dosen digabung dalam satu daftar "peserta": kelompok dulu, baru dosen
        self.nama_kelompok = sorted({k for x in self.sesi for k in x.kelompok})
        self.nama_dosen = sorted({d for x in self.sesi for d in x.dosen})
        G = len(self.nama_kelompok)
        ang = [(self.nama_kelompok.index(k), x.idx) for x in self.sesi for k in x.kelompok]
        ang += [(G + self.nama_dosen.index(d), x.idx) for x in self.sesi for d in x.dosen]
        self.angg_peserta = np.array([a for a, _ in ang], int)
        self.angg_sesi = np.array([b for _, b in ang], int)
        # tabel pola harian (bitmask sesi terisi) -> jumlah jeda dan kelebihan beban
        m = self.n_sesi_hari
        self.pola_jeda, self.pola_padat = np.zeros(2**m, int), np.zeros(2**m, int)
        for p in range(2**m):
            isi = [b for b in range(m) if p >> b & 1]
            if isi:
                self.pola_jeda[p] = isi[-1] - isi[0] + 1 - len(isi)
                self.pola_padat[p] = max(0, len(isi) - MAKS_SESI_HARIAN)


def _pisah(teks) -> tuple[str, ...]:
    return tuple(t.strip() for t in str(teks).split(";") if t.strip())


def _baca(sumber, kolom: list[str], nama: str) -> pd.DataFrame:
    """``sumber`` boleh path atau objek berkas (unggahan Streamlit)."""
    df = pd.read_csv(sumber, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    hilang = [k for k in kolom if k not in df.columns]
    if hilang:
        raise ValueError(f"{nama}: kolom wajib hilang: {hilang}")
    for k in kolom:
        if (df[k].str.strip() == "").any():
            raise ValueError(f"{nama}: kolom '{k}' ada yang kosong")
    return df


def _bulat(df: pd.DataFrame, kolom: list[str], nama: str) -> None:
    for k in kolom:
        try:
            df[k] = df[k].astype(int)
        except ValueError as e:
            raise ValueError(f"{nama}: kolom '{k}' harus bilangan bulat") from e


def load_data(matkul=None, ruang=None, slot=None, pref=None, hanya_jadwal: bool = False) -> DataJadwal:
    """Muat dan validasi data. ``hanya_jadwal=True`` membuang sesi praktikum asumsi (49 kelas asli)."""
    mk = _baca(matkul or DATA_DIR / "matkul.csv", KOLOM_MATKUL, "matkul.csv")
    _bulat(mk, ["id", "semester", "sks", "jumlah_mhs"], "matkul.csv")
    for k in ("paralel", "blok", "sumber"):
        if k not in mk.columns:
            mk[k] = ""
    if hanya_jadwal:
        mk = mk[mk["sumber"] != "asumsi"]
    mk = mk.sort_values("id").reset_index(drop=True)
    if mk["id"].duplicated().any():
        raise ValueError("matkul.csv: ada id ganda")

    rg = _baca(ruang or DATA_DIR / "ruang.csv", KOLOM_RUANG, "ruang.csv")
    _bulat(rg, ["id_ruang", "kapasitas"], "ruang.csv")
    rg = rg.sort_values("id_ruang").reset_index(drop=True)
    sl = _baca(slot or DATA_DIR / "slot.csv", KOLOM_SLOT, "slot.csv")
    _bulat(sl, ["id_slot", "sesi"], "slot.csv")
    sl = sl.sort_values("id_slot").reset_index(drop=True)
    for df, k, nm in ((rg, "id_ruang", "ruang.csv"), (sl, "id_slot", "slot.csv")):
        if df[k].tolist() != list(range(len(df))):
            raise ValueError(f"{nm}: {k} harus berurutan 0..N-1")
    if mk["jumlah_mhs"].max() > rg["kapasitas"].max():
        raise ValueError("Ada kelas yang lebih besar dari ruang terbesar")

    sesi = [
        Sesi(i, int(r.id), r.kode, r.matkul, r.kelas, r.jenis, int(r.semester), _pisah(r.dosen),
             _pisah(r.kelompok), int(r.jumlah_mhs), r.paralel.strip(), r.blok.strip())
        for i, r in enumerate(mk.itertuples(index=False))
    ]
    for kode in {s.paralel for s in sesi if s.paralel}:
        ang = [s for s in sesi if s.paralel == kode]
        for i, a in enumerate(ang):
            for b in ang[i + 1:]:
                if set(a.dosen) & set(b.dosen) or set(a.kelompok) & set(b.kelompok):
                    raise ValueError(f"Kelas paralel '{kode}' berbagi dosen/kelompok, mustahil satu slot")

    preferensi: dict[str, set[int]] = {}
    sumber_pref = pref if pref is not None else DATA_DIR / "pref_dosen.csv"
    if not isinstance(sumber_pref, Path) or sumber_pref.exists():
        df = pd.read_csv(sumber_pref, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        for r in df.itertuples(index=False):
            ids = {int(x) for x in _pisah(r.slot_tidak_diinginkan)}
            if ids and not (0 <= min(ids) and max(ids) < len(sl)):
                raise ValueError(f"pref_dosen.csv: slot di luar rentang untuk {r.dosen}")
            preferensi[r.dosen] = ids
    return DataJadwal(sesi, rg, sl, preferensi)
