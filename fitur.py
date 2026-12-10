"""
Modul fitur untuk proyek prediksi gagal bayar kartu kredit (UCI Default of Credit Card Clients).

File ini HARUS berada satu folder dengan model_terbaik.pkl dan app.py, karena pipeline
menyimpan referensi ke fungsi `tambah_fitur` di modul ini (bukan salinannya).
"""
import numpy as np
import pandas as pd

BULAN = ["SEP", "AUG", "JUL", "JUN", "MAY", "APR"]          # terbaru -> terlama (2005)
PAY = [f"PAY_{b}" for b in BULAN]                           # status pembayaran
BILL = [f"BILL_AMT_{b}" for b in BULAN]                     # jumlah tagihan
PAYAMT = [f"PAY_AMT_{b}" for b in BULAN]                    # jumlah pembayaran

# Urutan kolom sama dengan X1..X23 pada UCI dataset 350
NAMA_KOLOM = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"] + PAY + BILL + PAYAMT

FITUR_TAMBAHAN = ["JML_BULAN_TELAT", "MAKS_TELAT", "RATA_PAY", "RASIO_BAYAR", "UTILISASI", "TREN_TAGIHAN"]


def tambah_fitur(X: pd.DataFrame) -> pd.DataFrame:
    """Pembersihan kode tak terdokumentasi + fitur turunan. Tanpa 'belajar' dari data (aman dari leakage)."""
    X = X.copy()
    if "EDUCATION" in X:
        X["EDUCATION"] = X["EDUCATION"].replace({0: 4, 5: 4, 6: 4})   # kode 0,5,6 tak terdokumentasi -> "lainnya"
    if "MARRIAGE" in X:
        X["MARRIAGE"] = X["MARRIAGE"].replace({0: 3})

    pay = X[PAY]
    X["JML_BULAN_TELAT"] = (pay > 0).sum(axis=1)               # berapa bulan dari 6 yang terlambat
    X["MAKS_TELAT"] = pay.max(axis=1)
    X["RATA_PAY"] = pay.mean(axis=1)

    total_tagihan = X[BILL].sum(axis=1)
    total_bayar = X[PAYAMT].sum(axis=1)
    rasio = total_bayar / total_tagihan.where(total_tagihan > 0)
    X["RASIO_BAYAR"] = rasio.clip(0, 1).fillna(1.0)            # tidak ada tagihan -> dianggap lunas

    limit = X["LIMIT_BAL"].replace(0, np.nan)
    X["UTILISASI"] = (X["BILL_AMT_SEP"] / limit).clip(-1, 3).fillna(0)
    X["TREN_TAGIHAN"] = ((X["BILL_AMT_SEP"] - X["BILL_AMT_APR"]) / limit).clip(-3, 3).fillna(0)
    return X
