"""Aplikasi Streamlit: skrining risiko gagal bayar kartu kredit (prototipe akademik)."""
import json
import os

import joblib
import pandas as pd
import streamlit as st

import fitur  # noqa: F401  (wajib diimpor agar joblib dapat memuat pipeline)

BASE = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="Skrining Risiko Gagal Bayar", page_icon="💳", layout="wide")


@st.cache_resource
def muat():
    model = joblib.load(os.path.join(BASE, "model", "model_terbaik.pkl"))
    meta = json.load(open(os.path.join(BASE, "model", "meta_model.json"), encoding="utf-8"))
    return model, meta


model, meta = muat()
BULAN_LABEL = ["September", "Agustus", "Juli", "Juni", "Mei", "April"]

PAY_LABEL = {-2: "-2 · Tidak ada tagihan / tidak dipakai", -1: "-1 · Lunas tepat waktu",
             0: "0 · Bayar minimum (revolving)", **{i: f"{i} · Terlambat {i} bulan" for i in range(1, 9)}}

PRESET = {
    "Nasabah lancar": dict(limit=200000, age=42, edu=2, pay=[-1, -1, -1, -1, -1, -1],
                           bill=[30000, 28000, 25000, 27000, 26000, 24000], amt=[30000, 28000, 25000, 27000, 26000, 24000]),
    "Nasabah mulai menunggak": dict(limit=60000, age=29, edu=2, pay=[2, 2, 1, 0, 0, -1],
                                    bill=[58000, 56000, 54000, 50000, 47000, 40000], amt=[0, 2000, 1500, 2000, 2500, 3000]),
}


def terapkan(nama):
    p = PRESET[nama]
    st.session_state.update({"limit": p["limit"], "age": p["age"], "edu": p["edu"]})
    for i in range(6):
        st.session_state[f"pay{i}"], st.session_state[f"bill{i}"], st.session_state[f"amt{i}"] = p["pay"][i], p["bill"][i], p["amt"][i]


if "limit" not in st.session_state:
    terapkan("Nasabah lancar")

st.title("💳 Skrining Risiko Gagal Bayar Kartu Kredit")
st.caption("Prototipe akademik, mini project Machine Learning. Model dilatih pada data nasabah Taiwan (April–September 2005), "
           "mata uang NT$. Bukan alat keputusan kredit yang sesungguhnya.")

c1, c2, c3 = st.columns(3)
c1.button("Isi contoh: nasabah lancar", on_click=terapkan, args=("Nasabah lancar",), use_container_width=True)
c2.button("Isi contoh: nasabah mulai menunggak", on_click=terapkan, args=("Nasabah mulai menunggak",), use_container_width=True)

st.subheader("1. Profil nasabah")
a, b, c = st.columns(3)
limit = a.number_input("Limit kredit (NT$)", min_value=10000, max_value=1_000_000, step=10000, key="limit")
age = b.number_input("Usia", min_value=18, max_value=100, key="age")
edu = c.selectbox("Pendidikan", [1, 2, 3, 4], key="edu",
                  format_func=lambda v: {1: "Pascasarjana", 2: "Universitas", 3: "SMA", 4: "Lainnya"}[v])
extra = {}
if "SEX" in meta["kolom_fitur"]:
    extra["SEX"] = a.selectbox("Jenis kelamin", [1, 2], format_func=lambda v: {1: "Laki-laki", 2: "Perempuan"}[v])
if "MARRIAGE" in meta["kolom_fitur"]:
    extra["MARRIAGE"] = b.selectbox("Status pernikahan", [1, 2, 3], format_func=lambda v: {1: "Menikah", 2: "Lajang", 3: "Lainnya"}[v])

st.subheader("2. Riwayat 6 bulan terakhir")
st.caption("Kolom pertama = bulan terbaru. Status pembayaran: -1 lunas tepat waktu, 1–8 terlambat N bulan; "
           "-2 dan 0 umumnya ditafsirkan sebagai tanpa tagihan dan bayar minimum.")
pay, bill, amt = [], [], []
cols = st.columns(6)
for i, col in enumerate(cols):
    col.markdown(f"**{BULAN_LABEL[i]}**")
    pay.append(col.selectbox("Status bayar", list(PAY_LABEL), format_func=lambda v: PAY_LABEL[v], key=f"pay{i}", label_visibility="collapsed" if i else "visible"))
    bill.append(col.number_input("Tagihan (NT$)", min_value=-200000, max_value=1_000_000, step=1000, key=f"bill{i}", label_visibility="collapsed" if i else "visible"))
    amt.append(col.number_input("Pembayaran (NT$)", min_value=0, max_value=1_000_000, step=1000, key=f"amt{i}", label_visibility="collapsed" if i else "visible"))
st.caption("Baris pada tiap bulan: status pembayaran, jumlah tagihan, jumlah pembayaran.")

if st.button("Prediksi", type="primary"):
    from fitur import BILL, PAY, PAYAMT
    row = {"LIMIT_BAL": limit, "EDUCATION": edu, "AGE": age, **extra}
    row.update(dict(zip(PAY, pay)))
    row.update(dict(zip(BILL, bill)))
    row.update(dict(zip(PAYAMT, amt)))
    x = pd.DataFrame([row])[meta["kolom_fitur"]]          # urutan kolom = data latih

    prob = float(model.predict_proba(x)[0, 1])
    ambang = float(meta["ambang"])
    berisiko = prob >= ambang

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Probabilitas gagal bayar", f"{prob:.1%}")
    m2.metric("Ambang keputusan", f"{ambang:.1%}")
    m3.metric("Keputusan", "TINJAU ULANG" if berisiko else "RISIKO RENDAH")
    st.progress(min(max(prob, 0.0), 1.0))
    if berisiko:
        st.warning("Skor melampaui ambang. Sarankan **peninjauan ulang manual** (verifikasi pendapatan, penyesuaian limit) "
                   "sebelum persetujuan. Ini bukan penolakan otomatis.")
    else:
        st.success("Skor di bawah ambang. Tidak ada tanda risiko tinggi dari data riwayat yang dimasukkan.")

with st.expander("Cara membaca hasil dan batas penggunaan"):
    st.markdown(f"""
- Skor adalah **probabilitas dari model**, bukan kepastian. Dasarnya: pola pembayaran 6 bulan terakhir.
- Ambang **{meta['ambang']:.1%}** dipilih agar biaya kesalahan minimum dengan asumsi gagal bayar yang terlewat
  **{meta['biaya_fn']}× lebih mahal** daripada peninjauan yang sebenarnya tidak perlu.
- Model: **{meta['model']}**. Pada test set: recall {meta['recall_test']:.0%}, precision {meta['precision_test']:.0%}, PR-AUC {meta['pr_auc_test']:.2f}.
- Data berasal dari satu bank di Taiwan tahun 2005. Distribusi nasabah lain dapat berbeda (*data drift*).
- Atribut sensitif (jenis kelamin, status pernikahan) {'**dipakai**' if 'SEX' in meta['kolom_fitur'] else '**tidak dipakai**'} sebagai fitur model.
""")
