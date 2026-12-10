"""E3b - AG UTS dengan anggaran aslinya (500 generasi, sekitar 49.000 evaluasi), 30 run."""
from umum import *
from src.pembanding import ag_uts


def kerja(seed):
    return baris("AG UTS 500 generasi", seed, ag_uts(DATA, seed, 100 + 98 * 499))


if __name__ == "__main__":
    df = pd.DataFrame(paralel(kerja, SEED_UJI))
    df.to_csv(HASIL / "e3b_ag_uts_mentah.csv", index=False)
    r = ringkas(df)
    r.to_csv(HASIL / "e3b_ag_uts_ringkas.csv", index=False)
    print(r.to_string())
