"""Membangun berkas CSV di folder data/ dari jadwal resmi TI Semester Ganjil 2026/2027.

Sumber: PDF "Jadwal Kuliah GANJIL 2026/2027 FT UPR" (Senin-Jumat, baris S-1 TI).
Jalankan dari folder proyek:  python skrip/bangun_data.py
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

# --- nama dosen persis seperti pada jadwal resmi ------------------------------------------
D = {
    "FEL": "Felicia Sylviana, S.T., M.M.", "PUR": "Purmasari, S.T., M.T.",
    "ENN": "Enny Dwi Oktaviani, S.Kom., M.Kom.", "WID": "Widiatry, S.T., M.T.",
    "DEV": "Devi Karolita, S.Kom., M.Kom., Ph.D.", "JAD": "Drs. Jadiaman Parhusip, M. Kom.",
    "RES": "Ressa Priskila, S.T., M.T.", "ABE": "Abertun Sagit Sahay, S.T., M.Eng.",
    "DED": "Deddy Ronaldo, S.T., M.T.", "LIC": "Licantik, S.Kom., M.Kom.",
    "NOV": "Nova Noor Kamala Sari, S.T., M.Kom.", "EFR": "Efrans Christian, S.T., M.T.",
    "CHR": "Christian Novan, M.Eng", "RON": "Rony Teguh, S.Kom., M.T., Ph.D.",
    "AGU": "Agus Sehatman Saragih, S.T., M.Eng.", "LIY": "Liyando Hermawan Hasibuan, S.T., M.Kom.",
    "SEP": "Septian Geges, S.Kom., M.Kom.", "TOM": "Tomas Leonardo, S.T., M.T.I.",
    "NVR": "Novera Kristianti, S.T., M.T.", "NAH": "Nahumi Nugrahaningsih, S.T., M.T., Ph.D.",
    "ARI": "Ariesta Lestari, S.Kom., M.Cs., Ph.D.", "DOD": "Dody Ariyantho Kusma Wijaya, S.Hut., M.Si.",
    "REZ": "Muhammad Rezeki, S.Pd.I., M.Pd", "SUR": "Suryadi, S.Th., M.Pd.",
    "DHA": "Dr. Dhanu Pitoyo, M.Si.", "IDA": "Ida Bagus Suryanatha, S.Sos., MA.",
    "YOS": "Dr. Yosep, S.Hut., M.Si.", "SYA": "Dr. Syamhudian Noor, S.H.I., M.Ag.",
}

# --- kelas paralel A/B: kode, matkul, sem, sks, mhs total, praktikum?, hari, mulai, selesai,
#     (dosen A, ruang A), (dosen B, ruang B)
AB = [
    ("1DCP171030", "Aljabar Linear Matriks", 1, 3, 93, 0, "Senin", "07.00", "09.30", ("FEL PUR", "GKTA-LT4"), ("ENN WID", "GKTA-LT5")),
    ("1DCP541030", "Logika Diskrit", 1, 3, 96, 0, "Senin", "12.00", "14.30", ("WID NOV", "FT4"), ("EFR CHR", "FT5")),
    ("1DCP561030", "Arsitektur dan Organisasi Komputer", 1, 3, 91, 0, "Senin", "14.30", "17.00", ("JAD LIC", "FT6"), ("RON PUR", "FT7")),
    ("1DCP081032", "Algoritma dan Pemrograman I", 1, 3, 92, 1, "Selasa", "09.30", "12.00", ("WID NOV", "GKTA-LT4"), ("ABE TOM", "GKTA-LT5")),
    ("1DCP531030", "Pengantar Teknik Informatika", 1, 3, 93, 0, "Selasa", "12.00", "14.30", ("FEL LIC", "FT6"), ("JAD PUR", "FT7")),
    ("1DCP111032", "Sistem Digital", 1, 3, 93, 1, "Rabu", "07.00", "09.30", ("NAH AGU", "FT3"), ("SEP LIY", "FT4")),
    ("1DCP213032", "Pemrograman Berorientasi Objek", 3, 3, 93, 1, "Selasa", "07.00", "09.30", ("WID TOM", "FT5"), ("EFR PUR", "FT6")),
    ("1DCP223030", "Interaksi Manusia dan Komputer", 3, 3, 94, 0, "Selasa", "12.50", "15.20", ("DEV FEL", "GKTA-LT4"), ("LIC DED", "GKTA-LT5")),
    ("1DCP913030", "Kompleksitas Algoritma", 3, 3, 95, 0, "Rabu", "09.30", "12.00", ("AGU TOM", "GKTA-LT4"), ("ARI LIY", "GKTA-LT5")),
    ("1DCP623030", "Kecerdasan Buatan", 3, 3, 94, 0, "Rabu", "14.30", "17.00", ("ARI NVR", "FT9"), ("RON RES", "AUDIT")),
    ("1DCP313032", "Jaringan Komputer", 3, 3, 94, 1, "Kamis", "12.50", "15.20", ("AGU LIY", "FT8"), ("SEP CHR", "FT9")),
    ("1DCP571032", "Basis Data I", 3, 3, 93, 1, "Jumat", "07.00", "09.30", ("DEV CHR", "GKTA-LT4"), ("EFR NOV", "GKTA-LT5")),
    ("1DCP206020", "Metodologi Penelitian", 5, 3, 84, 0, "Senin", "07.00", "09.30", ("FEL PUR", "FT6"), ("DEV JAD", "FT7")),
    ("1DCP946030", "Analisis dan Desain Perangkat Lunak", 5, 3, 79, 0, "Senin", "09.30", "12.00", ("RES ABE", "GKTA-LT4"), ("DED LIC", "GKTA-LT5")),
    ("1DCP905030", "Keamanan Data dan Informasi", 5, 3, 12, 0, "Senin", "14.30", "17.00", ("AGU LIY", "FT8"), ("SEP CHR", "FT9")),
    ("1DCP925032", "Pengolahan Citra Digital", 5, 3, 88, 1, "Selasa", "08.40", "11.10", ("DED NVR", "FT4"), ("NAH TOM", "FT8")),
    ("1DCP855030", "Jaringan Syaraf Tiruan", 5, 3, 83, 0, "Rabu", "12.50", "15.20", ("SEP NVR", "GKTA-LT4"), ("NAH RON", "GKTA-LT5")),
    ("1DCP685032", "Data Mining", 5, 3, 86, 0, "Kamis", "10.20", "12.50", ("NAH ARI", "FT5"), ("EFR NOV", "FT6")),
]

# --- kelas tunggal: kode, matkul, sem, sks, mhs, dosen, hari, mulai, selesai, ruang, blok
TUNGGAL = [
    ("1DCP051020", "Kalkulus I", 1, 2, 95, "ABE RON", "Kamis", "09.30", "11.10", "FT7", ""),
    ("1DCP523020", "Bahasa Inggris", 3, 2, 91, "REZ", "Kamis", "08.40", "10.20", "AUDIT", ""),
    ("1DCU043020", "Agama Kristen", 3, 2, 50, "SUR", "Jumat", "10.20", "12.00", "FT6", "AGAMA"),
    ("1DCU063020", "Agama Hindu/Kaharingan", 3, 2, 1, "DHA IDA", "Jumat", "10.20", "12.00", "PRIVAT", "AGAMA"),
    ("1DCU053020", "Agama Katolik", 3, 2, 6, "YOS", "Jumat", "10.20", "12.00", "FT3", "AGAMA"),
    ("1DCU033020", "Agama Islam", 3, 2, 32, "SYA", "Jumat", "14.30", "16.10", "FT5", "AGAMA"),
    ("1DCU105020", "Pancasila", 5, 2, 28, "DOD", "Kamis", "07.00", "08.40", "AUDIT", ""),
    ("1DCP717030", "Penjaminan Mutu Perangkat Lunak", 7, 3, 4, "DED JAD", "Selasa", "12.00", "14.30", "FT5", ""),
    ("1DCP727030", "Requirement Engineering", 7, 3, 102, "RES ENN", "Selasa", "14.30", "17.00", "AUDIT", ""),
    ("1DCP737030", "Administrasi Basis Data", 7, 3, 104, "DEV", "Rabu", "12.50", "15.20", "FT8", ""),
    ("1DCP987030", "Visualisasi Data", 7, 3, 99, "ARI", "Kamis", "12.00", "14.30", "AUDIT", ""),
    ("1DCP707030", "Deep Learning", 7, 3, 35, "NVR", "Jumat", "07.00", "09.30", "FT4", ""),
    ("1DCP787030", "Algoritma Genetik (MKP)", 7, 3, 3, "NVR", "Jumat", "14.30", "17.00", "FT6", ""),
]

HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat"]
BLOK = [("07.00", "09.30"), ("09.30", "12.00"), ("12.00", "14.30"), ("14.30", "17.00")]
RUANG = ["FT3", "FT4", "FT5", "FT6", "FT7", "FT8", "FT9", "AUDIT", "GKTA-LT4", "GKTA-LT5"]


def nama(kode: str) -> str:
    return "; ".join(D[k] for k in kode.split())


def bangun():
    baris, resmi = [], []

    def tambah(kode, mk, kelas, jenis, sem, sks, dosen, kelompok, mhs, paralel, blok, sumber, jadwal=None):
        i = len(baris) + 1
        baris.append([i, kode, mk, kelas, jenis, sem, sks, nama(dosen), kelompok, mhs, paralel, blok, sumber])
        if jadwal:
            resmi.append([i, *jadwal])

    def kel(sem, kelas):
        if sem == 7:
            return "Sem 7"
        return f"Sem {sem}-{kelas}" if kelas in "AB" else f"Sem {sem}-A; Sem {sem}-B"

    for kode, mk, sem, sks, mhs, _, hari, m, s, (da, ra), (db, rb) in AB:
        # kolom "Jlm Mhs" pada jadwal resmi = total A+B, dibagi rata (A mendapat sisa)
        tambah(kode, mk, "A", "Teori", sem, sks, da, kel(sem, "A"), math.ceil(mhs / 2), kode, "", "jadwal", (hari, m, s, ra))
        tambah(kode, mk, "B", "Teori", sem, sks, db, kel(sem, "B"), mhs // 2, kode, "", "jadwal", (hari, m, s, rb))
    for kode, mk, sem, sks, mhs, dsn, hari, m, s, r, blok in TUNGGAL:
        tambah(kode, mk, "-", "Teori", sem, sks, dsn, kel(sem, "-"), mhs, "", blok, "jadwal", (hari, m, s, r))
    # ASUMSI: matkul bertanda *) pada jadwal resmi punya sesi praktikum, diampu anggota tim dosen
    for kode, mk, sem, sks, mhs, prak, *_x, (da, _ra), (db, _rb) in AB:
        if prak:
            tambah(kode + "P", "Prak. " + mk, "A", "Praktikum", sem, 1, da.split()[-1], kel(sem, "A"), math.ceil(mhs / 2), "", "", "asumsi")
            tambah(kode + "P", "Prak. " + mk, "B", "Praktikum", sem, 1, db.split()[-1], kel(sem, "B"), mhs // 2, "", "", "asumsi")

    # kapasitas: jumlah mahasiswa TI terbanyak di ruang itu pada jadwal resmi, dibulatkan ke atas kelipatan 10
    mhs = {b[0]: b[9] for b in baris}
    ruang = [(i, r, 10 * math.ceil(max(mhs[x[0]] for x in resmi if x[4] == r) / 10)) for i, r in enumerate(RUANG)]

    slot = []
    for h in HARI:
        sesi = 0
        for j, (m, s) in enumerate(BLOK):
            if h == "Jumat" and j == 2:
                continue  # waktu salat Jumat; pada jadwal resmi TI juga kosong
            sesi += 1
            slot.append((len(slot), h, sesi, m, s))

    # S1 (proksi): hari di luar hari mengajar dosen pada jadwal resmi = slot tidak diinginkan
    hari_ajar: dict[str, set] = {}
    for x in resmi:
        for d in baris[x[0] - 1][7].split("; "):
            hari_ajar.setdefault(d, set()).add(x[1])
    pref = [(d, ";".join(str(s[0]) for s in slot if s[1] not in hs)) for d, hs in sorted(hari_ajar.items())]

    kol = ["id", "kode", "matkul", "kelas", "jenis", "semester", "sks", "dosen", "kelompok", "jumlah_mhs", "paralel", "blok", "sumber"]
    tulis("matkul.csv", kol, baris)
    tulis("ruang.csv", ["id_ruang", "nama_ruang", "kapasitas"], ruang)
    tulis("slot.csv", ["id_slot", "hari", "sesi", "jam_mulai", "jam_selesai"], slot)
    tulis("pref_dosen.csv", ["dosen", "slot_tidak_diinginkan"], pref)
    tulis("jadwal_resmi.csv", ["id", "hari", "jam_mulai", "jam_selesai", "ruang"], resmi)
    n = sum(b[-1] == "jadwal" for b in baris)
    print(f"{len(baris)} sesi ({n} dari jadwal resmi, {len(baris)-n} praktikum asumsi), "
          f"{len({b[1] for b in baris})} kode matkul, {len(hari_ajar)} dosen, {len(ruang)} ruang, {len(slot)} slot")
    print(ruang)


def tulis(berkas, kolom, baris):
    with open(DATA / berkas, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(kolom)
        w.writerows(baris)


if __name__ == "__main__":
    bangun()
