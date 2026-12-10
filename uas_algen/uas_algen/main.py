"""Menjalankan AG dari terminal.

    python main.py --seed 1
    python main.py --seed 3 --pop 100 --pc 0.8 --pm 0.01 --seleksi turnamen
    python main.py --hanya-jadwal          # 49 kelas asli tanpa sesi praktikum asumsi
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.data_loader import load_data
from src.export import csv_bytes, excel_bytes, tabel_mingguan
from src.ga import GAConfig, jalankan_ga
from src.verifier import verifikasi


def main() -> None:
    d = GAConfig()
    p = argparse.ArgumentParser(description="Penjadwalan kuliah TI dengan Algoritma Genetika (UAS)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--pop", type=int, default=d.pop_size)
    p.add_argument("--evaluasi", type=int, default=d.maks_evaluasi, help="anggaran evaluasi")
    p.add_argument("--pc", type=float, default=d.pc)
    p.add_argument("--pm", type=float, default=d.pm)
    p.add_argument("--seleksi", choices=["turnamen", "roulette", "ranking"], default=d.seleksi)
    p.add_argument("--hanya-jadwal", action="store_true")
    p.add_argument("--output", default="output")
    a = p.parse_args()

    data = load_data(hanya_jadwal=a.hanya_jadwal)
    h = jalankan_ga(data, GAConfig(pop_size=a.pop, maks_evaluasi=a.evaluasi, pc=a.pc, pm=a.pm,
                                   seleksi=a.seleksi, seed=a.seed))
    v = verifikasi(h.kromosom, data)
    print(f"Sesi {data.n_gen} | generasi {h.generasi} | evaluasi {h.evaluasi} | {h.waktu:.1f} detik")
    print(f"Penalti {h.penalti:.0f} | fitness {h.fitness:.4f} | rincian {h.rincian}")
    print("Verifikator:", "VALID, tidak ada bentrok" if v["valid"] else v["detail"])
    for k in data.nama_kelompok:
        print(f"\n== {k} ==")
        print(tabel_mingguan(h.kromosom, data, kelompok=k).replace("\n", " + ", regex=True).to_string())
    out = Path(a.output)
    out.mkdir(exist_ok=True)
    (out / "jadwal_terbaik.csv").write_bytes(csv_bytes(h.kromosom, data))
    (out / "jadwal_terbaik.xlsx").write_bytes(excel_bytes(h.kromosom, data))
    print(f"\nTersimpan di {out}/jadwal_terbaik.csv dan .xlsx")


if __name__ == "__main__":
    main()
