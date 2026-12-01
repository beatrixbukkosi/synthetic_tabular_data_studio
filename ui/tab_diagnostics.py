import streamlit as st
from visuals import plot_correlation_heatmap, plot_feature_distribution


def render(results, target_col, gc, ctgan):
    st.subheader("Column-Level Marginal Fidelity")
    st.markdown(
        "Select any **numerical** or **categorical** column to verify whether the synthesizers reproduced the real-world statistical distribution."
    )

    all_cols = results["real_train"].columns.tolist()
    default_feat_idx = all_cols.index(target_col) if target_col in all_cols else 0
    selected_col = st.selectbox(
        "Select feature to inspect:",
        options=all_cols,
        index=default_feat_idx,
    )
    st.plotly_chart(
        plot_feature_distribution(
            results["real_train"], gc["data"], ctgan["data"], selected_col
        ),
        use_container_width=True,
    )

    st.divider()
    st.subheader("Inter-Feature Correlation Preservation")
    st.markdown(
        "Lower **Mean Absolute Correlation Drift (MAE)** means the synthetic data faithfully preserved relationships between numerical columns."
    )

    if gc["corr"]["real_corr"] is not None:
        m1, m2 = st.columns(2)
        m1.metric(
            "Gaussian Copula — Correlation Drift (MAE ↓)",
            f"{gc['corr']['mae']:.4f}",
        )
        m2.metric(
            "CTGAN — Correlation Drift (MAE ↓)",
            f"{ctgan['corr']['mae']:.4f}",
        )

        h1, h2, h3 = st.columns(3)
        with h1:
            st.plotly_chart(
                plot_correlation_heatmap(gc["corr"]["real_corr"], "Real Training Data"),
                use_container_width=True,
            )
        with h2:
            st.plotly_chart(
                plot_correlation_heatmap(gc["corr"]["syn_corr"], "Gaussian Copula"),
                use_container_width=True,
            )
        with h3:
            st.plotly_chart(
                plot_correlation_heatmap(ctgan["corr"]["syn_corr"], "CTGAN"),
                use_container_width=True,
            )
    else:
        st.info("At least two numerical columns are required to compute correlation heatmaps.")