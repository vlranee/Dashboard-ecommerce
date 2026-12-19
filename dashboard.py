import os

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Dashboard E-Commerce Olist", page_icon="🛒", layout="wide")

# Palet warna (mengikuti gaya dashboard referensi)
PRIMARY, SECONDARY, GREEN, AMBER = "#3b82f6", "#7c3aed", "#10b981", "#f59e0b"
MUTED, TEXT = "#cbd5e1", "#374151"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Kompatibel dengan Streamlit versi lama (use_container_width) maupun baru (width="stretch")
_ST_VER = tuple(int(p) for p in st.__version__.split(".")[:2] if p.isdigit())
_STRETCH = {"width": "stretch"} if _ST_VER >= (1, 50) else {"use_container_width": True}

CSS = """
<style>
.stApp { background: #f7f8fa; color: #1f2937; }
.block-container { max-width: 1400px; padding-top: 1.2rem; padding-bottom: 2rem; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

.hdr { display:flex; align-items:center; justify-content:space-between; background:#fff;
       border:1px solid #e5e7eb; border-radius:1rem; padding:.9rem 1.25rem;
       box-shadow:0 1px 3px rgba(0,0,0,.06); margin-bottom:1rem; }
.hdr-l { display:flex; align-items:center; gap:.75rem; }
.logo { width:2.4rem; height:2.4rem; border-radius:.6rem; background:#3b82f6; display:flex;
        align-items:center; justify-content:center; }
.hdr-t { font-size:1.15rem; font-weight:700; color:#111827; line-height:1.2; }
.hdr-s { font-size:.75rem; color:#6b7280; }
.badge { font-size:.75rem; font-weight:600; color:#065f46; background:rgba(16,185,129,.1);
         border:1px solid rgba(16,185,129,.25); border-radius:999px; padding:.25rem .8rem; white-space:nowrap; }
.dot { display:inline-block; width:.4rem; height:.4rem; border-radius:50%; background:#10b981; margin-right:.4rem; }

.sec { font-size:.78rem; font-weight:700; letter-spacing:.07em; text-transform:uppercase;
       color:#6b7280; margin:1.6rem 0 .3rem 0; }
.note { font-size:.85rem; color:#6b7280; margin:0 0 .6rem 0; }

.kpi-grid { display:grid; grid-template-columns:repeat(4, minmax(0, 1fr)); gap:1rem; margin:.4rem 0 .2rem 0; }
.kpi { background:#fff; border:1px solid #e5e7eb; border-left-width:4px; border-radius:1rem;
       padding:1rem 1.25rem; box-shadow:0 1px 3px rgba(0,0,0,.06); }
.kpi-l { font-size:.72rem; font-weight:600; text-transform:uppercase; letter-spacing:.06em; color:#6b7280; }
.kpi-v { font-size:1.65rem; font-weight:700; color:#111827; line-height:1.2; margin:.2rem 0; white-space:nowrap; }
.kpi-s { font-size:.72rem; color:#9ca3af; }
@media (max-width: 900px) { .kpi-grid { grid-template-columns:repeat(2, minmax(0, 1fr)); } }

div[data-testid="stPlotlyChart"] { background:#fff; border:1px solid #e5e7eb; border-radius:1rem;
       padding:.4rem .6rem; box-shadow:0 1px 3px rgba(0,0,0,.06); }
.card { background:#fff; border:1px solid #e5e7eb; border-radius:1rem; padding:1.1rem 1.4rem;
        box-shadow:0 1px 3px rgba(0,0,0,.06); min-height:340px; }
.card h4 { font-size:.95rem; font-weight:600; color:#374151; margin:0 0 .8rem 0; }
.card ul { padding-left:1.1rem; margin:0; }
.card li { font-size:.88rem; color:#4b5563; margin-bottom:.7rem; line-height:1.5; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ helper
def fmt_int(n) -> str:
    return f"{int(round(n)):,}".replace(",", ".")


def fmt_dec(x, d=2) -> str:
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def show_chart(fig):
    st.plotly_chart(fig, **_STRETCH)


def style_fig(fig, title, height=340, legend=False):
    fig.update_layout(
        title=dict(text=title, x=0.01, xanchor="left", font=dict(size=14, color=TEXT)),
        height=height, margin=dict(l=10, r=10, t=55, b=10),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font=dict(color=TEXT, size=12), showlegend=legend,
    )
    return fig


def section(title, note=None):
    st.markdown(f'<div class="sec">{title}</div>', unsafe_allow_html=True)
    if note:
        st.markdown(f'<p class="note">{note}</p>', unsafe_allow_html=True)


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(os.path.join(BASE_DIR, "main_data.csv"), parse_dates=["order_purchase_timestamp"])
    df["purchase_date"] = df["order_purchase_timestamp"].dt.date
    return df


def build_order_df(df: pd.DataFrame) -> pd.DataFrame:
    """Ubah data level item menjadi data level pesanan (1 baris = 1 pesanan)."""
    return (
        df.groupby("order_id")
        .agg(
            customer_unique_id=("customer_unique_id", "first"),
            customer_state=("customer_state", "first"),
            purchase_date=("order_purchase_timestamp", "first"),
            delivery_days=("delivery_days", "first"),
            delay_days=("delay_days", "first"),
            is_late=("is_late", "first"),
            review_score=("review_score", "first"),
            revenue=("price", "sum"),
        )
        .reset_index()
    )


def build_rfm(order_df: pd.DataFrame) -> pd.DataFrame:
    ref_date = order_df["purchase_date"].max() + pd.Timedelta(days=1)
    rfm = (
        order_df.groupby("customer_unique_id")
        .agg(last_purchase=("purchase_date", "max"), frequency=("order_id", "nunique"), monetary=("revenue", "sum"))
        .reset_index()
    )
    rfm["recency"] = (ref_date - rfm["last_purchase"]).dt.days
    # Binning kuartil: skor 1-4 (4 = terbaik). rank(method="first") mencegah error saat nilai kembar.
    rfm["r_score"] = pd.qcut(rfm["recency"].rank(method="first"), 4, labels=[4, 3, 2, 1]).astype(int)
    rfm["m_score"] = pd.qcut(rfm["monetary"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)

    def segment(row):
        if row["frequency"] >= 2 and row["r_score"] >= 3:
            return "Loyal (repeat & aktif)"
        if row["frequency"] >= 2:
            return "Repeat tidak aktif"
        if row["r_score"] >= 3 and row["m_score"] >= 3:
            return "Baru bernilai tinggi"
        if row["r_score"] >= 3:
            return "Baru bernilai rendah"
        if row["m_score"] >= 3:
            return "Pernah bernilai tinggi, lama tak kembali"
        return "Tidak aktif"

    rfm["segment"] = rfm.apply(segment, axis=1)
    return rfm


# ------------------------------------------------------------------ header & filter
data = load_data()
header_slot = st.empty()

min_date, max_date = data["purchase_date"].min(), data["purchase_date"].max()
all_states = sorted(data["customer_state"].unique())

if "date_range" not in st.session_state:
    st.session_state["date_range"] = (min_date, max_date)
if "states" not in st.session_state:
    st.session_state["states"] = []


def reset_filters():
    st.session_state["date_range"] = (min_date, max_date)
    st.session_state["states"] = []


section("Filter")
f1, f2, f3 = st.columns([2, 3, 1])
date_range = f1.date_input("Rentang tanggal pesanan", key="date_range", min_value=min_date, max_value=max_date)
selected_states = f2.multiselect("State pelanggan (kosongkan = semua state)", all_states, key="states")
with f3:
    st.markdown('<div style="height:1.75rem"></div>', unsafe_allow_html=True)
    st.button("Reset filter", on_click=reset_filters)

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = date_range
else:  # pengguna baru memilih satu tanggal
    start_date, end_date = min_date, max_date
states_used = selected_states or all_states

filtered = data[
    (data["purchase_date"] >= start_date)
    & (data["purchase_date"] <= end_date)
    & (data["customer_state"].isin(states_used))
]

LOGO = ('<svg width="20" height="20" fill="none" stroke="white" viewBox="0 0 24 24"><path stroke-linecap="round" '
        'stroke-linejoin="round" stroke-width="2" d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 '
        '002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 '
        '2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z"/></svg>')


def render_header(n_orders):
    header_slot.markdown(
        '<div class="hdr"><div class="hdr-l"><div class="logo">' + LOGO + '</div><div>'
        '<div class="hdr-t">Dashboard Analisis E-Commerce Olist</div>'
        '<div class="hdr-s">Pesanan terkirim, Januari 2017 - Agustus 2018. Revenue = harga barang (tanpa ongkir)</div>'
        '</div></div><div class="badge"><span class="dot"></span>' + fmt_int(n_orders) + ' pesanan</div></div>',
        unsafe_allow_html=True,
    )


if filtered.empty:
    render_header(0)
    st.warning("Tidak ada data untuk filter yang dipilih. Ubah rentang tanggal atau pilihan state.")
    st.stop()

order_df = build_order_df(filtered)
render_header(len(order_df))

# ------------------------------------------------------------------ KPI
n_orders = order_df["order_id"].nunique()
revenue = filtered["price"].sum()
n_customers = order_df["customer_unique_id"].nunique()
avg_review = order_df["review_score"].mean()
late_rate = order_df["is_late"].mean() * 100
n_late = int(order_df["is_late"].sum())


def kpi(label, value, sub, color):
    return (f'<div class="kpi" style="border-left-color:{color}"><div class="kpi-l">{label}</div>'
            f'<div class="kpi-v">{value}</div><div class="kpi-s">{sub}</div></div>')


section("Ringkasan")
st.markdown(
    '<div class="kpi-grid">'
    + kpi("Total Revenue", f"R$ {fmt_dec(revenue / 1e6)} jt", f"Rata-rata R$ {fmt_int(revenue / n_orders)} per pesanan", PRIMARY)
    + kpi("Total Pesanan", fmt_int(n_orders), f"{fmt_int(n_customers)} pelanggan unik", SECONDARY)
    + kpi("Rata-rata Review", fmt_dec(avg_review), "Skala 1 - 5", GREEN)
    + kpi("Pesanan Terlambat", f"{fmt_dec(late_rate, 1)}%", f"{fmt_int(n_late)} pesanan melewati estimasi", AMBER)
    + "</div>",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ pertanyaan 1
category = (
    filtered.groupby("product_category_en")
    .agg(revenue=("price", "sum"), orders=("order_id", "nunique"))
    .sort_values("revenue", ascending=False)
    .reset_index()
)
category["share_pct"] = category["revenue"] / category["revenue"].sum() * 100
top5_share = category["share_pct"].head(5).sum()

section("Pertanyaan 1: Kategori produk dengan revenue tertinggi dan terendah",
        f"5 kategori teratas menyumbang <b>{fmt_dec(top5_share)}%</b> dari total revenue. "
        "Kategori terbawah hanya memiliki sedikit pesanan, jadi baca angkanya dengan hati-hati.")

top_n = category.head(5).sort_values("revenue").copy()
top_n["label"] = top_n.apply(lambda r: f"R$ {fmt_dec(r['revenue'] / 1e6)} jt ({fmt_dec(r['share_pct'], 1)}%)", axis=1)
bottom_n = category.tail(5).sort_values("revenue").copy()
bottom_n["label"] = bottom_n.apply(lambda r: f"R$ {fmt_int(r['revenue'])} ({fmt_int(r['orders'])} pesanan)", axis=1)

c1, c2 = st.columns(2)
with c1:
    fig = px.bar(top_n, x="revenue", y="product_category_en", orientation="h", text="label")
    fig.update_traces(marker_color=[MUTED] * (len(top_n) - 1) + [PRIMARY], textposition="outside", cliponaxis=False)
    fig.update_xaxes(visible=False, range=[0, top_n["revenue"].max() * 1.5])
    fig.update_yaxes(title=None, showgrid=False)
    show_chart(style_fig(fig, "5 Kategori dengan Revenue Tertinggi"))
with c2:
    fig = px.bar(bottom_n, x="revenue", y="product_category_en", orientation="h", text="label")
    fig.update_traces(marker_color=[PRIMARY] + [MUTED] * (len(bottom_n) - 1), textposition="outside", cliponaxis=False)
    fig.update_xaxes(visible=False, range=[0, bottom_n["revenue"].max() * 1.9])
    fig.update_yaxes(title=None, showgrid=False)
    show_chart(style_fig(fig, "5 Kategori dengan Revenue Terendah"))

# ------------------------------------------------------------------ pertanyaan 2
top_states = order_df["customer_state"].value_counts().head(10).index
state_perf = (
    order_df[order_df["customer_state"].isin(top_states)]
    .groupby("customer_state")
    .agg(orders=("order_id", "count"), late_pct=("is_late", "mean"), avg_review=("review_score", "mean"))
    .reset_index()
)
state_perf["late_pct"] *= 100
on_time = order_df.loc[~order_df["is_late"].astype(bool), "review_score"].mean()
late = order_df.loc[order_df["is_late"].astype(bool), "review_score"].mean()

section("Pertanyaan 2: Keterlambatan pengiriman dan review di 10 state dengan pesanan terbanyak")

c1, c2 = st.columns(2)
with c1:
    d = state_perf.sort_values("late_pct", ascending=False).copy()
    d["label"] = d["late_pct"].map(lambda v: f"{fmt_dec(v, 1)}%")
    fig = px.bar(d, x="customer_state", y="late_pct", text="label")
    fig.update_traces(marker_color=[PRIMARY] + [MUTED] * (len(d) - 1), textposition="outside", cliponaxis=False)
    fig.add_hline(y=late_rate, line_dash="dash", line_color="#6b7280",
                  annotation_text=f"Rata-rata {fmt_dec(late_rate, 1)}%", annotation_position="top right")
    fig.update_yaxes(title=None, ticksuffix="%", gridcolor="#eef0f3", range=[0, d["late_pct"].max() * 1.25])
    fig.update_xaxes(title=None)
    show_chart(style_fig(fig, "Persentase Pesanan Terlambat per State"))
with c2:
    d = state_perf.sort_values("avg_review").copy()
    d["label"] = d["avg_review"].map(lambda v: fmt_dec(v))
    fig = px.bar(d, x="customer_state", y="avg_review", text="label")
    fig.update_traces(marker_color=[PRIMARY] + [MUTED] * (len(d) - 1), textposition="outside", cliponaxis=False)
    fig.add_hline(y=avg_review, line_dash="dash", line_color="#6b7280",
                  annotation_text=f"Rata-rata {fmt_dec(avg_review)}", annotation_position="top right")
    fig.update_yaxes(title=None, gridcolor="#eef0f3", range=[0, 5.5])
    fig.update_xaxes(title=None)
    show_chart(style_fig(fig, "Rata-rata Review Score per State (1-5)"))

c1, c2 = st.columns(2)
with c1:
    tmp = order_df.copy()
    tmp["delay_group"] = pd.cut(
        tmp["delay_days"], bins=[-np.inf, 0, 3, 7, np.inf],
        labels=["Tepat waktu", "Telat 1-3 hari", "Telat 4-7 hari", "Telat >7 hari"],
    )
    dr = tmp.groupby("delay_group", observed=True).agg(
        orders=("order_id", "count"), avg_review=("review_score", "mean")).reset_index()
    dr["delay_group"] = dr["delay_group"].astype(str)
    dr["label"] = dr.apply(lambda r: f"{fmt_dec(r['avg_review'])} (n={fmt_int(r['orders'])})", axis=1)
    colors = {"Tepat waktu": MUTED, "Telat 1-3 hari": "#93c5fd", "Telat 4-7 hari": PRIMARY, "Telat >7 hari": "#1d4ed8"}
    fig = px.bar(dr, x="delay_group", y="avg_review", text="label")
    fig.update_traces(marker_color=[colors[g] for g in dr["delay_group"]], textposition="outside", cliponaxis=False)
    fig.update_yaxes(title=None, gridcolor="#eef0f3", range=[0, 5.5])
    fig.update_xaxes(title=None)
    show_chart(style_fig(fig, "Review Score Berdasarkan Lama Keterlambatan"))
with c2:
    worst_late = state_perf.loc[state_perf["late_pct"].idxmax()]
    worst_rev = state_perf.loc[state_perf["avg_review"].idxmin()]
    items = [
        f"<b>{worst_late['customer_state']}</b> paling sering terlambat: {fmt_dec(worst_late['late_pct'], 1)}% pesanan "
        f"(rata-rata semua pesanan {fmt_dec(late_rate, 1)}%).",
        f"<b>{worst_rev['customer_state']}</b> punya review terendah: {fmt_dec(worst_rev['avg_review'])} "
        f"(rata-rata {fmt_dec(avg_review)}).",
    ]
    if pd.notna(on_time) and pd.notna(late):
        items.append(f"Pesanan tepat waktu mendapat review <b>{fmt_dec(on_time)}</b>, sedangkan yang terlambat "
                     f"<b>{fmt_dec(late)}</b> (selisih {fmt_dec(on_time - late)} poin).")
    items.append("Makin lama keterlambatan, makin rendah review. Pola ini berupa asosiasi, bukan bukti sebab-akibat.")
    st.markdown('<div class="card"><h4>Temuan utama</h4><ul>' + "".join(f"<li>{i}</li>" for i in items)
                + "</ul></div>", unsafe_allow_html=True)

# ------------------------------------------------------------------ tren
section("Tren Bulanan")
metric = st.radio("Metrik", ["Jumlah pesanan", "Revenue (R$)"], horizontal=True)
ycol = "orders" if metric == "Jumlah pesanan" else "revenue"
monthly = (
    order_df.assign(month=order_df["purchase_date"].dt.to_period("M").dt.to_timestamp())
    .groupby("month").agg(orders=("order_id", "count"), revenue=("revenue", "sum")).reset_index()
)
fig = px.line(monthly, x="month", y=ycol, markers=True)
fig.update_traces(line_color=PRIMARY, line_width=3, marker_size=7)
peak = monthly.loc[monthly[ycol].idxmax()]
fig.add_annotation(x=peak["month"], y=peak[ycol], text=f"Puncak: {peak['month']:%b %Y}",
                   showarrow=True, arrowhead=2, ax=-60, ay=-30)
fig.update_yaxes(title=None, gridcolor="#eef0f3")
fig.update_xaxes(title=None, showgrid=False)
show_chart(style_fig(fig, f"{metric} per Bulan", height=320))

# ------------------------------------------------------------------ RFM & geospasial
section("Pelanggan (RFM) dan Sebaran Wilayah",
        "Segmentasi RFM memakai manual grouping dan binning kuartil. Pada peta, ukuran lingkaran = revenue, "
        "warna = persentase pesanan terlambat.")
rfm = build_rfm(order_df)
seg = (rfm.groupby("segment")
       .agg(customers=("customer_unique_id", "count"), total_monetary=("monetary", "sum")).reset_index())
seg["% Pelanggan"] = seg["customers"] / seg["customers"].sum() * 100
seg["% Revenue"] = seg["total_monetary"] / seg["total_monetary"].sum() * 100
seg_order = seg.sort_values("% Revenue")["segment"].tolist()
long = seg.melt(id_vars="segment", value_vars=["% Pelanggan", "% Revenue"], var_name="Metrik", value_name="persen")
long["label"] = long["persen"].map(lambda v: f"{fmt_dec(v, 1)}%")

c1, c2 = st.columns(2)
with c1:
    fig = px.bar(long, x="persen", y="segment", color="Metrik", barmode="group", orientation="h", text="label",
                 color_discrete_map={"% Pelanggan": MUTED, "% Revenue": PRIMARY},
                 category_orders={"segment": seg_order})
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_xaxes(visible=False, range=[0, long["persen"].max() * 1.25])
    fig.update_yaxes(title=None, showgrid=False)
    fig = style_fig(fig, "Segmen Pelanggan: Porsi Pelanggan vs Revenue", height=430, legend=True)
    fig.update_layout(legend=dict(orientation="h", x=1, xanchor="right", y=1.0, yanchor="bottom", title_text=""))
    show_chart(fig)
with c2:
    geo = (
        filtered.groupby("customer_state")
        .agg(lat=("lat", "mean"), lng=("lng", "mean"), revenue=("price", "sum"))
        .join(order_df.groupby("customer_state").agg(orders=("order_id", "count"), late_pct=("is_late", "mean")))
        .reset_index().dropna(subset=["lat", "lng"])
    )
    geo["late_pct"] *= 100
    fig = px.scatter(geo, x="lng", y="lat", size="revenue", color="late_pct", text="customer_state",
                     color_continuous_scale="YlOrRd", size_max=48,
                     hover_data={"revenue": ":,.0f", "orders": True, "late_pct": ":.1f", "lat": False, "lng": False},
                     labels={"late_pct": "% terlambat"})
    fig.update_traces(textposition="middle center", textfont_size=10, marker_line_width=0.6, marker_line_color="#333")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    fig = style_fig(fig, "Revenue dan Keterlambatan per State", height=430)
    fig.update_layout(coloraxis_colorbar=dict(title="% terlambat", thickness=10, len=0.7))
    show_chart(fig)

st.markdown('<p class="note" style="text-align:center;margin-top:1.5rem">Sumber data: Brazilian E-Commerce Public '
            'Dataset by Olist. Dibuat sebagai Proyek Analisis Data Dicoding.</p>', unsafe_allow_html=True)
