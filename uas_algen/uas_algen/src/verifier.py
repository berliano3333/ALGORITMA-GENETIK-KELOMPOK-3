"""Verifikator independen: memeriksa jadwal akhir dengan loop biasa dari data mentah.

Sengaja tidak memakai fungsi di ``fitness.py`` agar hasil AG diperiksa oleh kode yang berbeda.
"""
from __future__ import annotations

from collections import defaultdict


def verifikasi(kromosom, data) -> dict:
    R = len(data.ruang)
    kap = data.ruang["kapasitas"].tolist()
    nama_ruang = data.ruang["nama_ruang"].tolist()
    jumlah = dict.fromkeys(("H1", "H2", "H3", "H4", "H5"), 0)
    detail: list[str] = []
    per_slot = defaultdict(list)
    for s in data.sesi:
        g = int(kromosom[s.idx])
        per_slot[g // R].append((s, g % R))
        if s.jumlah_mhs > kap[g % R]:
            jumlah["H4"] += 1
            detail.append(f"H4: {s.label} ({s.jumlah_mhs} mhs) di {nama_ruang[g % R]} ({kap[g % R]} kursi)")
    for sl, isi in per_slot.items():
        info = data.slot.iloc[sl]
        waktu = f"{info['hari']} {info['jam_mulai']}"
        for i, (a, ra) in enumerate(isi):
            for b, rb in isi[i + 1:]:
                dosen = [d for d in a.dosen if d in b.dosen]
                if dosen:
                    jumlah["H1"] += 1
                    detail.append(f"H1: {waktu}, {dosen[0]} mengajar {a.label} dan {b.label}")
                if ra == rb:
                    jumlah["H2"] += 1
                    detail.append(f"H2: {waktu}, {nama_ruang[ra]} dipakai {a.label} dan {b.label}")
                if any(k in b.kelompok for k in a.kelompok) and not (a.blok != "" and a.blok == b.blok):
                    jumlah["H3"] += 1
                    detail.append(f"H3: {waktu}, mahasiswa {a.label} dan {b.label} bentrok")
    slot_paralel = defaultdict(list)
    for s in data.sesi:
        if s.paralel:
            slot_paralel[s.paralel].append((s, int(kromosom[s.idx]) // R))
    for kode, isi in slot_paralel.items():
        for s, sl in isi[1:]:
            if sl != isi[0][1]:
                jumlah["H5"] += 1
                detail.append(f"H5: {s.matkul}, kelas A dan B tidak satu slot")
    return {"valid": sum(jumlah.values()) == 0, "jumlah": jumlah, "detail": detail}
