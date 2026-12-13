import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import streamlit as st

# Konfigurasi halaman utama
st.set_page_config(
    page_title="Simulasi Sampling, 95% CI & Game Statistika",
    page_icon="📊",
    layout="wide"
)

# Styling global: kartu metrik kontras tinggi (aman untuk Dark Mode & Light Mode)
st.markdown("""
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .kpi-card {
        background: #ffffff;
        border: 1.5px solid #cbd5e1;
        border-radius: 12px;
        padding: 14px 18px;
        box-shadow: 0 3px 10px rgba(0, 0, 0, 0.14);
        margin-bottom: 0.5rem;
    }
    .kpi-label {
        color: #1e293b !important;
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 4px;
    }
    .kpi-value {
        color: #0f172a !important;
        font-size: 1.65rem;
        font-weight: 800;
        line-height: 1.2;
        font-variant-numeric: tabular-nums;
    }
    .kpi-sub {
        color: #475569 !important;
        font-size: 0.78rem;
        font-weight: 600;
        margin-top: 4px;
    }
    .game-banner {
        background: linear-gradient(135deg, #1e1b4b 0%, #312e81 100%);
        border: 1px solid #4338ca;
        border-radius: 12px;
        padding: 16px 20px;
        color: #f8fafc !important;
        margin-bottom: 1rem;
    }
    .game-banner h3 {
        color: #ffffff !important;
        margin: 0 0 4px 0;
        font-size: 1.2rem;
    }
    .game-banner p {
        color: #e0e7ff !important;
        margin: 0;
        font-size: 0.9rem;
    }
    </style>
""", unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, sub: str, value_color: str = "#0f172a") -> None:
    """Merender kartu metrik kustom dengan tulisan & angka berkontras tinggi."""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value" style="color: {value_color} !important;">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.title("📊 Simulasi Sampling Distribusi & 95% Confidence Interval")
st.caption(
    "Aplikasi dinamis untuk mengambil K sampel acak berukuran n dari data populasi 1.000 siswa, "
    "memvisualisasikan distribusi serta selang kepercayaan rata-ratanya, dan menguji intuisi lewat mini-game."
)

# --- SIDEBAR: KONTROL DINAMIS ---
with st.sidebar:
    st.header("⚙️ Parameter Simulasi")

    uploaded_file = st.file_uploader(
        "Upload File Excel (opsional)",
        type=["xlsx", "xls"],
        help="Jika kosong, program otomatis membaca 'data tugas 2 stat mat.xlsx' di folder yang sama."
    )

    K = st.slider("Jumlah Sampel (K)", min_value=2, max_value=50, value=20, step=1)
    n = st.number_input("Ukuran Tiap Sampel (n)", min_value=10, max_value=500, value=100, step=10)
    conf_level = st.selectbox(
        "Tingkat Kepercayaan",
        options=[0.90, 0.95, 0.99],
        index=1,
        format_func=lambda x: f"{int(x*100)}%"
    )

    st.divider()
    use_seed = st.checkbox("Gunakan Random Seed tetap", value=True)
    seed_val = st.number_input("Nilai Seed", min_value=0, max_value=99999, value=42, disabled=not use_seed)
    if not use_seed:
        st.button("🔄 Acak Ulang Sampel")


# --- MEMUAT DATA POPULASI ---
@st.cache_data
def load_population(file_source):
    df = pd.read_excel(file_source, sheet_name=0, header=None)
    return pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna().to_numpy(dtype=float)


try:
    source = uploaded_file if uploaded_file is not None else "data tugas 2 stat mat.xlsx"
    population = load_population(source)
except Exception as e:
    st.error(
        f"Gagal membaca file Excel: {e}. Pastikan 'data tugas 2 stat mat.xlsx' "
        "ada di folder yang sama atau upload lewat sidebar."
    )
    st.stop()

N_pop = len(population)
if n > N_pop:
    st.warning(f"Ukuran sampel n ({n}) tidak boleh melebihi ukuran populasi ({N_pop}).")
    st.stop()

mu_pop = float(np.mean(population))
sigma_pop = float(np.std(population, ddof=0))
min_pop = float(np.min(population))
max_pop = float(np.max(population))

# --- PROSES SAMPLING & PERHITUNGAN CI ---
rng = np.random.default_rng(int(seed_val) if use_seed else None)
samples = [rng.choice(population, size=int(n), replace=False) for _ in range(K)]

alpha = 1.0 - conf_level
t_crit = stats.t.ppf(1.0 - alpha / 2.0, df=int(n) - 1)

results = []
for i, s in enumerate(samples, start=1):
    x_bar = float(np.mean(s))
    s_std = float(np.std(s, ddof=1))
    se = s_std / math.sqrt(n)
    margin = t_crit * se
    ci_low = x_bar - margin
    ci_high = x_bar + margin
    covered = (ci_low <= mu_pop <= ci_high)
    results.append({
        "Sampel": f"Sampel {i}",
        "Index": i,
        "Mean": x_bar,
        "Std": s_std,
        "CI_Low": ci_low,
        "CI_High": ci_high,
        "Covered": covered
    })

res_df = pd.DataFrame(results)
coverage_pct = res_df["Covered"].mean() * 100
covered_count = int(res_df["Covered"].sum())

# --- RINGKASAN METRIK (TULISAN & ANGKA KONTRAS TINGGI) ---
col1, col2, col3, col4 = st.columns(4)
with col1:
    render_kpi_card("Ukuran Populasi (N)", f"{N_pop:,}", f"Min: {min_pop:.2f} | Max: {max_pop:.2f}")
with col2:
    render_kpi_card("Rata-rata Populasi (μ)", f"{mu_pop:.4f}", "Parameter sebenarnya (μ)")
with col3:
    render_kpi_card("Simpangan Baku (σ)", f"{sigma_pop:.4f}", f"t-kritis (df={int(n)-1}): {t_crit:.4f}")
with col4:
    cov_color = "#047857" if coverage_pct >= (conf_level * 100 - 10) else "#be123c"
    render_kpi_card(
        f"Cakupan {int(conf_level*100)}% CI",
        f"{covered_count}/{K} ({coverage_pct:.1f}%)",
        f"Target teoritis: {int(conf_level*100)}%",
        value_color=cov_color,
    )

st.write("")

# --- TABS VISUALISASI & GAME SIMULASI ---
tab1, tab2, tab3, tab4 = st.tabs([
    f"📈 Histogram Semua Sampel (K = {K})",
    f"🎯 Grafik {int(conf_level*100)}% Confidence Interval",
    "📋 Tabel Ringkasan Statistik",
    "🎮 Game: CI Sniper & Detektif Sampel"
])

# TAB 1: GRID HISTOGRAM DINAMIS
with tab1:
    cols_grid = min(4, K) if K <= 12 else 5
    rows_grid = math.ceil(K / cols_grid)

    x_min, x_max = min_pop, max_pop
    bins = np.linspace(x_min, x_max, 13)
    x_grid = np.linspace(x_min, x_max, 150)

    fig1, axes = plt.subplots(
        rows_grid, cols_grid,
        figsize=(3.4 * cols_grid, 2.7 * rows_grid),
        sharex=True, sharey=True
    )
    axes_flat = np.atleast_1d(axes).ravel()

    for idx in range(len(axes_flat)):
        ax = axes_flat[idx]
        if idx < K:
            s = samples[idx]
            row = res_df.iloc[idx]
            ax.hist(s, bins=bins, density=True, color="#3b82f6", alpha=0.65, edgecolor="white", linewidth=0.8)

            # Kurva pendekatan normal sampel
            pdf_curve = stats.norm.pdf(x_grid, loc=row["Mean"], scale=row["Std"])
            ax.plot(x_grid, pdf_curve, color="#1d4ed8", linewidth=1.5)

            # Garis rata-rata sampel & populasi
            ax.axvline(row["Mean"], color="#f59e0b", linestyle="-", linewidth=1.6, label="Mean Sampel" if idx == 0 else "")
            ax.axvline(mu_pop, color="#ef4444", linestyle="--", linewidth=1.3, label="Mean Populasi (μ)" if idx == 0 else "")

            ax.set_title(f"Sampel {idx+1} (x̄ = {row['Mean']:.2f})", fontsize=9.5, fontweight="bold", color="#1e293b")
            ax.grid(axis="y", linestyle=":", alpha=0.4)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        else:
            ax.axis("off")

    fig1.suptitle(
        f"Distribusi Panjang Pensil pada {K} Sampel Acak (n = {n})",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
        y=0.99
    )
    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig1.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.955),
            ncol=2,
            frameon=True
        )
    fig1.tight_layout(rect=[0, 0, 1, 0.92])
    st.pyplot(fig1, use_container_width=True)

# TAB 2: CATERPILLAR / FOREST PLOT 95% CI
with tab2:
    fig_height = max(4.8, 0.34 * K + 1.5)
    fig2, ax2 = plt.subplots(figsize=(10, fig_height), constrained_layout=True)

    ax2.axvline(mu_pop, color="#0f172a", linestyle="--", linewidth=1.8, zorder=2, label=f"Rata-rata Populasi μ = {mu_pop:.4f}")

    for _, row in res_df.iterrows():
        y_pos = row["Index"]
        color = "#10b981" if row["Covered"] else "#f43f5e"
        ax2.plot([row["CI_Low"], row["CI_High"]], [y_pos, y_pos], color=color, linewidth=2.3, zorder=3)
        ax2.scatter(row["Mean"], y_pos, color=color, s=42, zorder=4, edgecolors="white", linewidth=0.7)

    # Legend manual agar jelas
    ax2.plot([], [], color="#10b981", marker="o", linewidth=2.3, label="Mencakup μ (Berhasil)")
    ax2.plot([], [], color="#f43f5e", marker="o", linewidth=2.3, label="Tidak Mencakup μ (Meleset)")

    ax2.set_yticks(res_df["Index"])
    ax2.set_yticklabels(res_df["Sampel"], fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("Panjang Pensil (Rata-rata & Selang Kepercayaan)", fontsize=10.5, fontweight="bold")
    ax2.set_title(
        f"{int(conf_level*100)}% Confidence Interval Rata-rata untuk {K} Sampel (Cakupan: {covered_count}/{K} = {coverage_pct:.1f}%)",
        fontsize=12, fontweight="bold", color="#0f172a"
    )
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="best", frameon=True)

    st.pyplot(fig2, use_container_width=True)

# TAB 3: TABEL & EKSPOR CSV
with tab3:
    display_df = res_df[["Sampel", "Mean", "Std", "CI_Low", "CI_High", "Covered"]].copy()
    display_df["Status"] = display_df["Covered"].map({True: "✅ Mencakup μ", False: "❌ Meleset"})
    display_df = display_df.drop(columns=["Covered"])

    st.dataframe(
        display_df.style.format({"Mean": "{:.4f}", "Std": "{:.4f}", "CI_Low": "{:.4f}", "CI_High": "{:.4f}"}),
        use_container_width=True,
        hide_index=True
    )

    csv_data = display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Hasil Perhitungan (CSV)",
        data=csv_data,
        file_name=f"hasil_simulasi_K{K}_n{n}.csv",
        mime="text/csv"
    )

# =============================================================================
# TAB 4: GAME INTERAKTIF (CI SNIPER & DETEKTIF SAMPEL)
# =============================================================================
with tab4:
    st.markdown(
        """
        <div class="game-banner">
            <h3>🎮 Laboratorium Simulasi Interaktif: Pencil Length CI Hunter</h3>
            <p>Uji intuisi statistikmu langsung menggunakan populasi 1.000 panjang pensil siswa dari file Excel!
            Ambil sampel berukuran n = 100, perkirakan parameter populasi, dan raih skor tertinggi.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    game_mode = st.radio(
        "Pilih Mode Permainan:",
        ["🎯 Mode 1: CI Sniper (Tebak & Tangkap μ Populasi)", "⚡ Mode 2: Detektif Sampel (Tantangan Cepat)"],
        horizontal=True,
    )

    # -------------------------------------------------------------------------
    # MODE 1: CI SNIPER
    # -------------------------------------------------------------------------
    if game_mode.startswith("🎯"):
        if "sniper_best" not in st.session_state:
            st.session_state.sniper_best = 0
        if "sniper_round" not in st.session_state:
            st.session_state.sniper_round = 1
        if "sniper_clue_sample" not in st.session_state:
            st.session_state.sniper_clue_sample = np.random.default_rng().choice(population, size=100, replace=False)
        if "sniper_result" not in st.session_state:
            st.session_state.sniper_result = None

        g_top1, g_top2, g_top3 = st.columns([2, 2, 1])
        with g_top1:
            render_kpi_card("Ronde Aktif", f"Ronde #{st.session_state.sniper_round}", "Ukuran tiap sampel: n = 100 siswa")
        with g_top2:
            render_kpi_card("Rekor Skor Tertinggi", f"{st.session_state.sniper_best} Poin", "Kumpulkan poin akurasi + presisi CI")
        with g_top3:
            st.write("")
            if st.button("🎲 Ronde Baru", use_container_width=True):
                st.session_state.sniper_round += 1
                st.session_state.sniper_clue_sample = np.random.default_rng().choice(population, size=100, replace=False)
                st.session_state.sniper_result = None
                st.rerun()

        clue = st.session_state.sniper_clue_sample
        clue_mean = float(np.mean(clue))
        clue_std = float(np.std(clue, ddof=1))

        col_clue, col_action = st.columns([1.15, 1])

        with col_clue:
            st.subheader("🔍 Petunjuk Awal (1 Sampel Acak n = 100)")
            st.info(
                f"Inspektor mengambil **1 sampel awal (n = 100)** dari 1.000 pensil siswa:\n\n"
                f"- Rata-rata sampel petunjuk (**x̄₁**): **`{clue_mean:.3f}`**\n"
                f"- Simpangan baku sampel (**s₁**): **`{clue_std:.3f}`**\n"
                f"- Rentang nilai di sampel ini: **`{np.min(clue):.2f}`** s.d. **`{np.max(clue):.2f}`**"
            )

            fig_clue, ax_c = plt.subplots(figsize=(5.5, 2.7), constrained_layout=True)
            ax_c.hist(clue, bins=12, color="#6366f1", alpha=0.75, edgecolor="white")
            ax_c.axvline(clue_mean, color="#f59e0b", linewidth=2.2, label=f"x̄₁ = {clue_mean:.2f}")
            ax_c.set_title("Distribusi 100 Pensil pada Sampel Petunjuk", fontsize=10, fontweight="bold")
            ax_c.set_xlabel("Panjang Pensil")
            ax_c.set_ylabel("Frekuensi")
            ax_c.spines["top"].set_visible(False)
            ax_c.spines["right"].set_visible(False)
            ax_c.legend()
            st.pyplot(fig_clue, use_container_width=True)

        with col_action:
            st.subheader("🕹️ Atur Strategi Tembakan CI")
            guess_mu = st.slider(
                "1. Tebakanmu untuk Rata-rata Populasi (μ sebenarnya):",
                min_value=round(min_pop + 2.0, 2),
                max_value=round(max_pop - 2.0, 2),
                value=round(clue_mean, 2),
                step=0.02,
            )

            k_game = st.select_slider(
                "2. Jumlah Sampel Baru yang Ditembakkan (K):",
                options=[5, 10, 15, 20],
                value=10,
            )

            conf_choice = st.radio(
                "3. Pilih Tingkat Kepercayaan (Risk vs Reward):",
                options=[0.90, 0.95, 0.99],
                index=1,
                format_func=lambda c: (
                    f"90% CI (+25 poin/hit, -15/miss — Sempit & Berisiko)" if c == 0.90 else
                    f"95% CI (+18 poin/hit, -15/miss — Standar Seimbang)" if c == 0.95 else
                    f"99% CI (+12 poin/hit, -15/miss — Lebar & Aman)"
                ),
            )

            if st.button("🚀 Tembak K Sampel & Buka Hasil!", type="primary", use_container_width=True):
                g_rng = np.random.default_rng()
                g_samples = [g_rng.choice(population, size=100, replace=False) for _ in range(k_game)]
                g_t = stats.t.ppf(1.0 - (1.0 - conf_choice) / 2.0, df=99)

                g_rows = []
                hits = 0
                for idx_g, gs in enumerate(g_samples, start=1):
                    gm = float(np.mean(gs))
                    gsd = float(np.std(gs, ddof=1))
                    g_me = g_t * (gsd / 10.0)
                    low_g, high_g = gm - g_me, gm + g_me
                    is_hit = (low_g <= mu_pop <= high_g)
                    if is_hit:
                        hits += 1
                    g_rows.append({
                        "Sampel": f"Tembakan #{idx_g}",
                        "Idx": idx_g,
                        "Mean": gm,
                        "Low": low_g,
                        "High": high_g,
                        "Hit": is_hit,
                    })

                misses = k_game - hits
                hit_reward = 25 if conf_choice == 0.90 else (18 if conf_choice == 0.95 else 12)
                ci_score = (hits * hit_reward) - (misses * 15)

                err_mu = abs(guess_mu - mu_pop)
                accuracy_bonus = max(0, int(round(150 * math.exp(-3.5 * err_mu))))
                total_score = max(0, ci_score + accuracy_bonus)

                if total_score > st.session_state.sniper_best:
                    st.session_state.sniper_best = total_score

                st.session_state.sniper_result = {
                    "rows": pd.DataFrame(g_rows),
                    "hits": hits,
                    "k": k_game,
                    "conf": conf_choice,
                    "guess_mu": guess_mu,
                    "err_mu": err_mu,
                    "ci_score": ci_score,
                    "acc_bonus": accuracy_bonus,
                    "total_score": total_score,
                }

        # Tampilkan hasil tembakan jika sudah ditembakkan
        if st.session_state.sniper_result is not None:
            res_g = st.session_state.sniper_result
            st.divider()

            score_val = res_g["total_score"]
            if score_val >= 260:
                rank_title = "🏆 Grandmaster Statistika"
            elif score_val >= 190:
                rank_title = "🥇 Senior Data Inspector"
            elif score_val >= 120:
                rank_title = "🥈 Statistikawan Muda"
            else:
                rank_title = "🎯 Perlu Kalibrasi Sampel"

            st.success(
                f"### Hasil Ronde #{st.session_state.sniper_round}: **{score_val} Poin** — {rank_title}\n"
                f"- **Rata-rata Populasi Sebenarnya (μ):** `{mu_pop:.4f}` | **Tebakanmu:** `{res_g['guess_mu']:.2f}` "
                f"(Selisih: `{res_g['err_mu']:.4f}` → Bonus Akurasi: **+{res_g['acc_bonus']} poin**)\n"
                f"- **Tembakan {int(res_g['conf']*100)}% CI:** **{res_g['hits']} dari {res_g['k']}** sampel berhasil menangkap μ "
                f"(Skor CI: **{res_g['ci_score']} poin**)"
            )

            fig_g, ax_g = plt.subplots(figsize=(10, max(3.6, 0.34 * res_g["k"] + 1.2)), constrained_layout=True)
            ax_g.axvline(mu_pop, color="#0f172a", linestyle="--", linewidth=2.0, label=f"μ Sebenarnya = {mu_pop:.4f}")
            ax_g.axvline(res_g["guess_mu"], color="#6366f1", linestyle=":", linewidth=2.0, label=f"Tebakanmu = {res_g['guess_mu']:.2f}")

            for _, r_row in res_g["rows"].iterrows():
                c_hex = "#10b981" if r_row["Hit"] else "#f43f5e"
                ax_g.plot([r_row["Low"], r_row["High"]], [r_row["Idx"], r_row["Idx"]], color=c_hex, linewidth=2.5)
                ax_g.scatter(r_row["Mean"], r_row["Idx"], color=c_hex, s=46, zorder=4)

            ax_g.set_yticks(res_g["rows"]["Idx"])
            ax_g.set_yticklabels(res_g["rows"]["Sampel"], fontsize=9)
            ax_g.invert_yaxis()
            ax_g.set_xlabel("Panjang Pensil")
            ax_g.set_title("Visualisasi Hasil Tembakan Confidence Interval vs μ Populasi", fontweight="bold")
            ax_g.spines["top"].set_visible(False)
            ax_g.spines["right"].set_visible(False)
            ax_g.legend(loc="best")
            st.pyplot(fig_g, use_container_width=True)

    # -------------------------------------------------------------------------
    # MODE 2: DETEKTIF SAMPEL (KUIS CEPAT BERBASIS DATA EXCEL NYATA)
    # -------------------------------------------------------------------------
    else:
        if "detective_streak" not in st.session_state:
            st.session_state.detective_streak = 0
        if "detective_q" not in st.session_state:
            st.session_state.detective_q = None

        def generate_detective_question():
            d_rng = np.random.default_rng()
            q_samples = [d_rng.choice(population, size=100, replace=False) for _ in range(5)]
            t_95 = stats.t.ppf(0.975, df=99)
            stats_list = []
            for idx_q, qs in enumerate(q_samples, start=1):
                xm = float(np.mean(qs))
                xsd = float(np.std(qs, ddof=1))
                me = t_95 * (xsd / 10.0)
                stats_list.append({
                    "Label": f"Sampel {idx_q}",
                    "Mean": xm,
                    "Std": xsd,
                    "ME": me,
                    "CI_Low": xm - me,
                    "CI_High": xm + me,
                    "Captures": (xm - me <= mu_pop <= xm + me),
                })
            q_df = pd.DataFrame(stats_list)
            narrowest_idx = int(q_df["ME"].idxmin())
            narrowest_label = q_df.loc[narrowest_idx, "Label"]
            return {"df": q_df, "answer": narrowest_label, "answered": False}

        if st.session_state.detective_q is None:
            st.session_state.detective_q = generate_detective_question()

        d_col1, d_col2 = st.columns([3, 1])
        with d_col1:
            render_kpi_card(
                "Streak Jawaban Benar",
                f"🔥 {st.session_state.detective_streak} Beruntun",
                "Analisis 5 sampel baru (n = 100) dari populasi 1.000 siswa"
            )
        with d_col2:
            st.write("")
            if st.button("⏭️ Soal Berikutnya", use_container_width=True):
                st.session_state.detective_q = generate_detective_question()
                st.rerun()

        q_data = st.session_state.detective_q
        q_df = q_data["df"]

        st.subheader("🕵️ Tantangan: Manakah Sampel dengan 95% CI Paling Sempit (Presisi Tertinggi)?")
        st.write(
            "Dari 5 sampel berukuran **n = 100** yang baru diambil dari file Excel, perhatikan nilai "
            "**rata-rata sampel (x̄)** dan **simpangan baku sampel (s)** di bawah ini:"
        )

        st.dataframe(
            q_df[["Label", "Mean", "Std"]].style.format({"Mean": "{:.4f}", "Std": "{:.4f}"}),
            use_container_width=True,
            hide_index=True,
        )

        user_pick = st.radio(
            "Pilih jawabanmu:",
            options=q_df["Label"].tolist(),
            horizontal=True,
        )

        if st.button("✅ Kunci Jawaban", type="primary"):
            if not q_data["answered"]:
                q_data["answered"] = True
                if user_pick == q_data["answer"]:
                    st.session_state.detective_streak += 1
                else:
                    st.session_state.detective_streak = 0

            if user_pick == q_data["answer"]:
                st.success(
                    f"🎉 **Tepat Sekali!** **{q_data['answer']}** memiliki 95% CI paling sempit karena "
                    f"Margin of Error $ME = t_{{0.025;99}} \\cdot \\frac{{s}}{{\\sqrt{{100}}}}$ berbanding lurus "
                    f"dengan simpangan baku sampel ($s$) terkecil!"
                )
            else:
                st.error(
                    f"❌ Belum tepat. Jawaban yang benar adalah **{q_data['answer']}**, karena memiliki "
                    f"simpangan baku sampel ($s$) paling kecil sehingga lebar selang kepercayaannya paling sempit."
                )

            st.dataframe(
                q_df[["Label", "Mean", "Std", "ME", "CI_Low", "CI_High"]].style.format(
                    {"Mean": "{:.4f}", "Std": "{:.4f}", "ME": "{:.4f}", "CI_Low": "{:.4f}", "CI_High": "{:.4f}"}
                ),
                use_container_width=True,
                hide_index=True,
            )