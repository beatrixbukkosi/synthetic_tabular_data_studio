import streamlit as st
from visuals import plot_dcr_distributions, plot_tradeoff_scatter


def render(trtr, gc, ctgan):
    st.subheader("Utility (TSTR) vs. Record Distance (DCR) Scorecard")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("#### Real Data Baseline (TRTR)")
        st.metric(
            label="Real Accuracy (TRTR Baseline)",
            value=f"{trtr['accuracy']:.2%}",
            help="Train-on-Real, Test-on-Real accuracy — the benchmark target.",
        )
        st.metric(
            label="Real Weighted F1-Score",
            value=f"{trtr['f1']:.2%}",
        )
        st.metric(
            label="DCR to Itself (Reference)",
            value="0.0000",
            help="A real record has zero distance to itself. This is a distance reference, not a privacy score.",
        )

    with c2:
        st.markdown("#### Gaussian Copula")
        st.metric(
            label="TSTR Accuracy (Utility ↑)",
            value=f"{gc['tstr']['accuracy']:.2%}",
            delta=f"{(gc['tstr']['accuracy'] - trtr['accuracy']):+.2%} vs Real",
        )
        st.metric(
            label="TSTR Weighted F1-Score (↑)",
            value=f"{gc['tstr']['f1']:.2%}",
            delta=f"{(gc['tstr']['f1'] - trtr['f1']):+.2%} vs Real",
        )
        st.metric(
            label="Mean DCR (Distance to Real Data)",
            value=f"{gc['dcr']['mean']:.4f}",
            delta=f"P05 DCR: {gc['dcr']['p05']:.3f}",
            delta_color="off",
        )

    with c3:
        st.markdown("#### CTGAN (Deep Learning)")
        st.metric(
            label="TSTR Accuracy (Utility ↑)",
            value=f"{ctgan['tstr']['accuracy']:.2%}",
            delta=f"{(ctgan['tstr']['accuracy'] - trtr['accuracy']):+.2%} vs Real",
        )
        st.metric(
            label="TSTR Weighted F1-Score (↑)",
            value=f"{ctgan['tstr']['f1']:.2%}",
            delta=f"{(ctgan['tstr']['f1'] - trtr['f1']):+.2%} vs Real",
        )
        st.metric(
            label="Mean DCR (Distance to Real Data)",
            value=f"{ctgan['dcr']['mean']:.4f}",
            delta=f"P05 DCR: {ctgan['dcr']['p05']:.3f}",
            delta_color="off",
        )

    st.divider()

    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.plotly_chart(
            plot_tradeoff_scatter(trtr, gc, ctgan), use_container_width=True
        )
    with chart_right:
        st.plotly_chart(
            plot_dcr_distributions(gc["dcr"], ctgan["dcr"]), use_container_width=True
        )
