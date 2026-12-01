import streamlit as st

from ml_core import run_benchmark
from ui.layout import render_page_header
from ui.sidebar import render_sidebar
from ui.tab_data import render as render_data
from ui.tab_diagnostics import render as render_diagnostics
from ui.tab_explainer import render as render_explainer
from ui.tab_overview import render as render_overview

st.set_page_config(
    page_title="Synthetic Tabular Data Studio",
    page_icon="🧬",
    layout="wide",
)
render_page_header()

df, dataset_label, target_col, sample_size, ctgan_epochs, run_clicked = render_sidebar()

# --- RUN BENCHMARK ---
current_config = (dataset_label, target_col, sample_size, ctgan_epochs)
if run_clicked:
    try:
        with st.spinner(
            f"Fitting Gaussian Copula & CTGAN on '{dataset_label}' and computing metrics..."
        ):
            st.session_state["results"] = run_benchmark(
                df=df,
                target_column=target_col,
                sample_size=sample_size,
                ctgan_epochs=ctgan_epochs,
                random_state=42,
            )
            st.session_state["last_config"] = current_config
    except Exception as exc:
        st.error(f"Benchmark error: {exc}")
        st.stop()
elif "results" not in st.session_state:
    st.info("Choose your dataset and experiment settings, then click **Run Synthesis & Evaluation** to start.")
    st.stop()
elif st.session_state.get("last_config") != current_config:
    st.warning(
        "Dataset or parameters changed in the sidebar. Click **Run Synthesis & Evaluation** to recompute."
    )


results = st.session_state["results"]
trtr = results["trtr"]
gc = results["gaussian_copula"]
ctgan = results["ctgan"]

# --- AUTOMATED EXECUTIVE SUMMARY ---
better_utility = (
    "Gaussian Copula"
    if gc["tstr"]["accuracy"] >= ctgan["tstr"]["accuracy"]
    else "CTGAN"
)
larger_mean_dcr_model = (
    "Gaussian Copula" if gc["dcr"]["mean"] >= ctgan["dcr"]["mean"] else "CTGAN"
)
best_tstr_acc = max(gc["tstr"]["accuracy"], ctgan["tstr"]["accuracy"])
retention_pct = (best_tstr_acc / trtr["accuracy"] * 100) if trtr["accuracy"] > 0 else 0

st.markdown(
    f"""
    <div class="info-card">
        <b>Live Result Summary ({dataset_label}):</b> Trained on <b>{len(results['real_train'])}</b> real rows and tested on <b>{len(results['real_test'])}</b> held-out real rows.
        <b>{better_utility}</b> achieved higher ML utility (retaining <b>{retention_pct:.1f}%</b> of real-data accuracy when predicting <code>{target_col}</code>).
        <b>{larger_mean_dcr_model}</b> had the larger mean DCR, meaning its synthetic rows were farther from their nearest real training rows on average.
    </div>
    """,
    unsafe_allow_html=True,
)


tab_overview, tab_explainer, tab_diagnostics, tab_data = st.tabs(
    [
        "📊 1. Benchmark & Trade-Off",
        "🎓 2. Visual Metric Explainer (With Live Examples)",
        "🔬 3. Distributions & Correlations",
        "🗂️ 4. Synthetic Data Explorer",
    ]
)

with tab_overview:
    render_overview(trtr, gc, ctgan)
with tab_explainer:
    render_explainer(results, target_col, trtr, gc, ctgan)
with tab_diagnostics:
    render_diagnostics(results, target_col, gc, ctgan)
with tab_data:
    render_data(results, gc, ctgan)
