# Penjadwalan Kuliah TI UPR dengan Algoritma Genetika (UAS)

Lanjutan proyek UTS Kelompok 3. Program menyusun jadwal kuliah Teknik Informatika Semester Ganjil 2026/2027
tanpa bentrok, sekaligus menekan kendala lunak (preferensi dosen, jeda, beban harian, kelas sore, pemborosan ruang).
Semua operator AG ditulis sendiri, tanpa DEAP atau PyGAD.

## Memasang

Butuh Python 3.10 atau lebih baru.

```bash
pip install -r requirements.txt
```

## Menjalankan

```bash
streamlit run app.py            # aplikasi (untuk demo)
python main.py --seed 1         # satu run lewat terminal
python -m pytest -q             # unit test
```

## Mengulang eksperimen laporan

Jalankan berurutan. Hasil CSV masuk ke `output/eksperimen/`, gambar ke `output/gambar/`.

| Perintah | Isi | Perkiraan waktu (2 inti) |
| --- | --- | --- |
| `python eksperimen/e1_parameter.py` | 81 konfigurasi x 10 run, lalu 3 terbaik x 30 run | 55 menit |
| `python eksperimen/e1b_mutasi_kecil.py` | pm di bawah dan di atas 0,01, 30 run | 2 menit |
| `python eksperimen/e2_ablasi.py` | sumbangan tiap operator baru, 30 run | 5 menit |
| `python eksperimen/e3_pembanding.py` | AG UAS, AG UTS, HC, SA, greedy, 30 run | 3 menit |
| `python eksperimen/e3b_ag_uts_500gen.py` | AG UTS dengan anggaran asli 500 generasi | 1 menit |
| `python eksperimen/e4_bobot.py` | pengaruh bobot kendala keras, 30 run | 4 menit |
| `python eksperimen/e5_jadwal_resmi.py` | pemeriksaan jadwal resmi, 49 kelas | 1 menit |
| `python eksperimen/buat_gambar.py` dan `gambar_alir.py` | semua gambar laporan | 1 menit |

Seed sudah ditetapkan di `eksperimen/umum.py`, jadi nilai penalti akan sama persis. Yang bisa berbeda hanya waktu
komputasi dan baris "waktu sama", karena bergantung pada kecepatan komputer.

## Struktur

```
app.py                  aplikasi Streamlit
main.py                 versi terminal
data/                   matkul, ruang, slot, pref_dosen, jadwal_resmi (CSV)
src/data_loader.py      baca dan validasi data
src/fitness.py          kendala keras H1-H5, lunak S1-S6, fitness berbobot
src/operators.py        seleksi, crossover, mutasi, repair, elitisme
src/ga.py               loop evolusi
src/pembanding.py       AG UTS, Hill Climbing, Simulated Annealing, greedy
src/verifier.py         pemeriksa bentrok independen
src/export.py           ekspor CSV dan Excel
eksperimen/             skrip E1-E5 dan pembuat grafik
skrip/bangun_data.py    membuat CSV dari jadwal resmi
tests/                  unit test
```

## Data

- **49 kelas asli** dari jadwal resmi FT UPR (baris S-1 TI): mata kuliah, kelas, dosen, jumlah mahasiswa, ruang.
- **12 sesi praktikum adalah asumsi**, untuk mata kuliah bertanda `*)`, supaya skala mencapai sekitar 60 sesi.
- **Kapasitas ruang adalah perkiraan**: jumlah mahasiswa TI terbanyak di ruang itu, dibulatkan ke atas kelipatan 10.
- **Preferensi dosen adalah proksi**: hari di luar hari mengajar pada jadwal resmi dianggap tidak diinginkan.

Ganti CSV di folder `data/` bila prodi memberikan angka sebenarnya.
