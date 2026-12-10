"""Ekspor jadwal ke tabel mingguan, CSV, dan Excel."""
from __future__ import annotations

import io

import pandas as pd


def jadwal_panjang(krom, data) -> pd.DataFrame:
    baris = []
    for s in data.sesi:
        sl, rg = divmod(int(krom[s.idx]), data.n_ruang)
        i = data.slot.iloc[sl]
        baris.append({"Hari": i["hari"], "Jam": f"{i['jam_mulai']}-{i['jam_selesai']}",
                      "Ruang": data.ruang.iloc[rg]["nama_ruang"], "Kode": s.kode, "Mata Kuliah": s.matkul,
                      "Kelas": s.kelas, "Jenis": s.jenis, "Semester": s.semester,
                      "Kelompok": "; ".join(s.kelompok), "Dosen": "; ".join(s.dosen),
                      "Mahasiswa": s.jumlah_mhs, "_slot": sl})
    return pd.DataFrame(baris).sort_values(["_slot", "Ruang"]).drop(columns="_slot").reset_index(drop=True)


def tabel_mingguan(krom, data, kelompok: str | None = None, dosen: str | None = None, ruang: str | None = None) -> pd.DataFrame:
    """Tabel jam x hari. Bisa disaring menurut kelompok mahasiswa, dosen, atau ruang."""
    hari = list(dict.fromkeys(data.slot["hari"]))
    jam = sorted({f"{r.jam_mulai}-{r.jam_selesai}" for r in data.slot.itertuples()})
    sel = {(j, h): [] for j in jam for h in hari}
    for s in data.sesi:
        sl, rg = divmod(int(krom[s.idx]), data.n_ruang)
        nm = data.ruang.iloc[rg]["nama_ruang"]
        if (kelompok and kelompok not in s.kelompok) or (dosen and dosen not in s.dosen) or (ruang and ruang != nm):
            continue
        i = data.slot.iloc[sl]
        sel[(f"{i['jam_mulai']}-{i['jam_selesai']}", i["hari"])].append(f"{s.label} @ {nm}")
    t = pd.DataFrame([["\n".join(sorted(sel[(j, h)])) for h in hari] for j in jam], index=jam, columns=hari)
    t.index.name = "Jam"
    return t


def excel_bytes(krom, data) -> bytes:
    """Excel: jadwal lengkap, jadwal mingguan, per kelompok, per ruang."""
    from openpyxl.styles import Alignment, Font, PatternFill

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        jadwal_panjang(krom, data).to_excel(xw, sheet_name="Daftar", index=False)
        tabel_mingguan(krom, data).to_excel(xw, sheet_name="Mingguan")
        for k in data.nama_kelompok:
            tabel_mingguan(krom, data, kelompok=k).to_excel(xw, sheet_name=k[:31])
        for r in data.ruang["nama_ruang"]:
            tabel_mingguan(krom, data, ruang=r).to_excel(xw, sheet_name=f"Ruang {r}"[:31])
        for ws in xw.book.worksheets:
            ws.freeze_panes = "A2" if ws.title == "Daftar" else "B2"
            for c in ws[1]:
                c.font, c.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1F4E79")
            for kol in ws.columns:
                p = max(len(b) for c in kol for b in str(c.value or "").split("\n"))
                ws.column_dimensions[kol[0].column_letter].width = min(max(p + 2, 9), 48)
                for c in kol:
                    c.alignment = Alignment(wrap_text=True, vertical="top")
    return buf.getvalue()


def csv_bytes(krom, data) -> bytes:
    return jadwal_panjang(krom, data).to_csv(index=False).encode("utf-8-sig")
