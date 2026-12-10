import io
from dataclasses import replace

import numpy as np
import pytest

from src import operators as op
from src.data_loader import load_data
from src.export import csv_bytes, excel_bytes, jadwal_panjang
from src.fitness import KERAS, Bobot, komponen, penalti, rincian
from src.ga import GAConfig, jalankan_ga
from src.pembanding import ag_uts, greedy, hill_climbing, simulated_annealing, tetangga
from src.verifier import verifikasi

CEPAT = GAConfig(pop_size=30, maks_evaluasi=600, seed=1)


@pytest.fixture(scope="module")
def data():
    return load_data()


@pytest.fixture(scope="module")
def valid(data):
    """Jadwal tanpa bentrok dari greedy."""
    k = greedy(data, 0).kromosom
    assert verifikasi(k, data)["valid"]
    return k


@pytest.fixture
def rng():
    return np.random.default_rng(7)


def idx(data, matkul, kelas):
    return next(s.idx for s in data.sesi if s.matkul == matkul and s.kelas == kelas)


# ------------------------------------------------------------------------- data
def test_ukuran_data(data):
    assert (data.n_gen, data.n_ruang, data.n_slot, len(data.nama_dosen)) == (61, 10, 19, 28)
    assert load_data(hanya_jadwal=True).n_gen == 49


def test_pasangan_paralel(data):
    assert len(data.pairs_paralel) == 18
    for a, b in data.pairs_paralel:
        assert data.sesi[a].matkul == data.sesi[b].matkul


def test_agama_boleh_bersamaan(data):
    ag = [s.idx for s in data.sesi if s.blok == "AGAMA"]
    pasangan = {tuple(p) for p in data.pairs_kelompok}
    assert len(ag) == 4 and not any((a, b) in pasangan for a in ag for b in ag)


def test_data_salah_ditolak():
    with pytest.raises(ValueError, match="kolom wajib hilang"):
        load_data(matkul=io.StringIO("id,kode\n1,X\n"))


# ---------------------------------------------------------------------- fitness
def test_h1_dosen_bentrok(data, valid):
    k = valid.copy()
    a, b = idx(data, "Aljabar Linear Matriks", "A"), idx(data, "Metodologi Penelitian", "A")  # sama-sama Felicia & Purmasari
    k[b] = (k[a] // 10) * 10 + (k[a] % 10 + 1) % 10
    assert komponen(k, data)["H1"][0] >= 1


def test_h2_ruang_bentrok(data, valid):
    k = valid.copy()
    k[1] = k[0]
    assert komponen(k, data)["H2"][0] == 1


def test_h4_kapasitas(data, valid):
    k = valid.copy()
    i = next(s.idx for s in data.sesi if s.matkul == "Administrasi Basis Data")  # 104 mahasiswa
    k[i] = (k[i] // 10) * 10                                                       # FT3, 50 kursi
    assert komponen(k, data)["H4"][0] == 1


def test_h5_paralel(data, valid):
    k = valid.copy()
    b = data.pairs_paralel[0, 1]
    k[b] = (k[b] + 10) % 190
    assert komponen(k, data)["H5"][0] == 1


def test_s2_jeda_dan_s3_padat(data):
    assert data.pola_jeda[0b1001] == 2 and data.pola_jeda[0b0111] == 0 and data.pola_jeda[0] == 0
    assert data.pola_padat[0b1111] == 2 and data.pola_padat[0b0011] == 0


def test_bobot_keras_dominan(data, valid):
    """Satu pelanggaran keras harus lebih mahal dari seluruh penalti lunak jadwal acuan."""
    assert Bobot().keras > rincian(valid, data)["lunak"]


def test_fitness_cocok_dengan_verifikator(data, rng):
    pop = op.inisialisasi(rng, 40, data)
    k = komponen(pop, data)
    for i, krom in enumerate(pop):
        assert verifikasi(krom, data)["jumlah"] == {h: int(k[h][i]) for h in KERAS}


def test_penalti_populasi_sama_dengan_satuan(data, rng):
    pop = op.inisialisasi(rng, 10, data)
    assert np.allclose(penalti(pop, data), [penalti(k, data)[0] for k in pop])


# --------------------------------------------------------------------- operator
@pytest.mark.parametrize("metode", ["turnamen", "roulette", "ranking"])
def test_seleksi_memihak_yang_baik(data, rng, metode):
    pop = np.tile(np.arange(20)[:, None], (1, data.n_gen))
    terpilih = op.seleksi(metode, rng, pop, np.linspace(0.01, 1, 20), 2000)[:, 0]
    assert terpilih.mean() > 10.5


@pytest.mark.parametrize("metode", ["satu_titik", "uniform", "unit"])
def test_crossover_hanya_menukar_gen(data, rng, metode):
    induk = op.inisialisasi(rng, 20, data)
    anak = op.crossover(metode, rng, induk, 1.0, data)
    for i in range(0, 20, 2):
        assert (np.sort(anak[i:i + 2], 0) == np.sort(induk[i:i + 2], 0)).all()
    assert (op.crossover(metode, rng, induk, 0.0, data) == induk).all()


def test_crossover_unit_menjaga_paralel(data, rng):
    induk = op.mutasi_unit(rng, np.zeros((40, data.n_gen), int), 1.0, data)
    assert komponen(op.crossover("unit", rng, induk, 1.0, data), data)["H5"].sum() == 0


@pytest.mark.parametrize("fungsi", [op.mutasi_acak, op.mutasi_unit])
def test_mutasi(data, rng, fungsi):
    pop = op.inisialisasi(rng, 30, data)
    assert (fungsi(rng, pop, 0.0, data) == pop).all()
    baru = fungsi(rng, pop, 0.2, data)
    assert 0.1 < (baru != pop).mean() < 0.3 and baru.min() >= 0 and baru.max() <= data.max_gen


def test_pm_adaptif():
    assert op.pm_adaptif(0.01, 0) == 0.01
    assert op.pm_adaptif(0.01, 10) == pytest.approx(0.03) == op.pm_adaptif(0.01, 99)


def test_gen_bermasalah_sesuai_verifikator(data, rng, valid):
    assert not op.gen_bermasalah(valid[None], data).any()
    assert op.gen_bermasalah(op.inisialisasi(rng, 5, data), data).any(1).all()


def test_repair_mengurangi_pelanggaran(data, rng):
    pop = op.inisialisasi(rng, 30, data)
    awal = sum(komponen(pop, data)[h] for h in KERAS)
    akhir = sum(komponen(op.repair(rng, pop, data), data)[h] for h in KERAS)
    assert (akhir < awal).all() and akhir.mean() < 1


def test_repair_tidak_mengubah_jadwal_valid(data, rng, valid):
    assert (op.repair(rng, valid[None], data)[0] == valid).all()


def test_elitisme(data, rng):
    pop = op.inisialisasi(rng, 5, data)
    assert (op.elitisme(pop, np.array([.1, .5, .2, .9, .3]), 2) == pop[[3, 1]]).all()


# ---------------------------------------------------------------- AG & pembanding
def test_ga_reproducible_dan_monoton(data):
    a, b = jalankan_ga(data, CEPAT), jalankan_ga(data, CEPAT)
    assert (a.kromosom == b.kromosom).all() and a.penalti == b.penalti
    assert all(x >= y for x, y in zip(a.riwayat_terbaik, a.riwayat_terbaik[1:]))
    assert a.evaluasi <= CEPAT.maks_evaluasi and a.penalti == rincian(a.kromosom, data)["penalti"]


@pytest.mark.parametrize("ubah", [{"repair": False}, {"adaptif": False}, {"imigran": 0}, {"seleksi": "roulette"},
                                  {"crossover": "satu_titik", "mutasi": "acak"}])
def test_ga_semua_pilihan_jalan(data, ubah):
    h = jalankan_ga(data, replace(CEPAT, **ubah))
    assert h.kromosom.shape == (61,) and h.kromosom.max() <= data.max_gen


def test_ga_menghasilkan_jadwal_valid(data):
    h = jalankan_ga(data, CEPAT)
    assert h.valid and verifikasi(h.kromosom, data)["valid"]


@pytest.mark.parametrize("f", [hill_climbing, simulated_annealing, ag_uts])
def test_pembanding(data, f):
    h = f(data, seed=1, maks_evaluasi=500)
    assert h.evaluasi <= 500 and h.penalti == rincian(h.kromosom, data)["penalti"]


def test_tetangga_menjaga_rentang(data, rng):
    k = greedy(data, 0).kromosom
    for _ in range(300):
        k = tetangga(rng, k, data)
        assert 0 <= k.min() and k.max() <= data.max_gen
    assert komponen(k, data)["H5"][0] == 0


# ----------------------------------------------------------------------- ekspor
def test_ekspor(data, valid):
    assert len(jadwal_panjang(valid, data)) == 61
    assert csv_bytes(valid, data).count(b"\n") == 62
    assert excel_bytes(valid, data)[:2] == b"PK"
