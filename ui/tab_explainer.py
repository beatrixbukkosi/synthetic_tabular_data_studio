import html
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


def render(results, target_col, trtr, gc, ctgan):
    st.subheader("Understanding the Metrics Visually & With Concrete Examples")

    ex_col1, ex_col2 = st.columns(2)
    with ex_col1:
        st.markdown(
            f"""
            <div class="explain-box">
                <h4>1. Utility: What are TRTR & TSTR?</h4>
                <p>Imagine we want to train an AI classifier to predict <code>{target_col}</code>, but we are not allowed to share the real dataset.</p>
                <ul>
                    <li><b>TRTR (Train-on-Real, Test-on-Real):</b> We train a Random Forest on the 70% real training rows and test it on the 30% real test rows. Score: <b>{trtr['accuracy']:.2%}</b>. This is our gold-standard benchmark.</li>
                    <li><b>TSTR (Train-on-Synthetic, Test-on-Real):</b> We throw away the real training rows, train the classifier <i>purely</i> on fake synthetic rows, and test it on the <b>real</b> test rows.</li>
                    <li><b>How to read it:</b> Gaussian Copula scored <b>{gc['tstr']['accuracy']:.2%}</b> and CTGAN scored <b>{ctgan['tstr']['accuracy']:.2%}</b>. The closer TSTR is to TRTR, the better the generator preserved real-world patterns!</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with ex_col2:
        st.markdown(
            f"""
            <div class="explain-box">
                <h4>2. Record Similarity: What is DCR (Distance to Closest Record)?</h4>
                <p>DCR measures how close each generated row is to its nearest real training row.</p>
                <ul>
                    <li><b>How it works:</b> For every synthetic row, the app finds the nearest real training row and measures their Euclidean distance.</li>
                    <li><b>Very small DCR:</b> The synthetic row is very similar to a real training row. A value of zero means they match under this distance calculation. Close matches are worth inspecting.</li>
                    <li><b>Very large DCR:</b> The synthetic row is far from the real training rows. It may be unusual or less useful, so a larger value is not automatically better.</li>
                    <li><b>Current mean DCR:</b> Gaussian Copula: <b>{gc['dcr']['mean']:.3f}</b>. CTGAN: <b>{ctgan['dcr']['mean']:.3f}</b>. DCR describes similarity and does not prove privacy or data quality. Compare it with TSTR and the distribution charts.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    st.subheader("🔍 Concrete Live Example: Closest Synthetic vs. Real Record Pair")
    st.markdown(
        "The app starts with the generated record that has the smallest DCR for the selected model. Choose another record if you want to inspect its closest real training match."
    )

    model_choice = st.radio(
        "Inspect nearest neighbor pair for:",
        options=["Gaussian Copula", "CTGAN"],
        horizontal=True,
    )
    selected_res = gc if model_choice == "Gaussian Copula" else ctgan
    closest_syn_idx = int(np.argmin(selected_res["dcr"]["distances"]))
    synthetic_idx = st.selectbox(
        "Choose a synthetic record to inspect:",
        options=range(len(selected_res["data"])),
        index=closest_syn_idx,
        format_func=lambda idx: (
            f"Synthetic row #{idx} — DCR: {selected_res['dcr']['distances'][idx]:.4f}"
        ),
    )
    matched_real_idx = int(selected_res["dcr"]["nearest_indices"][synthetic_idx])
    pair_distance = float(selected_res["dcr"]["distances"][synthetic_idx])

    st.info(
        f"**{model_choice}:** Synthetic row `#{synthetic_idx}` is closest to real training row `#{matched_real_idx}`. "
        f"Their DCR distance is **{pair_distance:.4f}** (model mean: `{selected_res['dcr']['mean']:.4f}`)."
    )

    real_row = results["real_train"].iloc[matched_real_idx]
    synthetic_row = selected_res["data"].iloc[synthetic_idx]
    comparison_rows = []
    for column in results["real_train"].columns:
        real_value = real_row[column]
        synthetic_value = synthetic_row[column]
        if pd.api.types.is_numeric_dtype(results["real_train"][column]):
            real_number = 0.0 if pd.isna(real_value) else float(real_value)
            synthetic_number = 0.0 if pd.isna(synthetic_value) else float(synthetic_value)
            real_column = results["real_train"][column].fillna(0).astype(float)
            scale = float(real_column.std(ddof=0)) or 1.0
            component = abs(synthetic_number - real_number) / scale
            status = "Same" if component == 0 else "Different"
        else:
            real_category = "Missing" if pd.isna(real_value) else str(real_value)
            synthetic_category = "Missing" if pd.isna(synthetic_value) else str(synthetic_value)
            same_category = real_category == synthetic_category
            real_categories = set(
                results["real_train"][column].fillna("Missing").astype(str).unique()
            )
            component = 0.0 if same_category else (2 ** 0.5 if synthetic_category in real_categories else 1.0)
            status = "Same" if same_category else "Different"

        comparison_rows.append(
            {
                "Feature": column,
                "DCR contribution": component,
                "Real value": str(real_value),
                "Synthetic value": str(synthetic_value),
                "Status": status,
            }
        )

    st.markdown("#### Which features contribute to this distance?")
    st.caption(
        "Longer bars mean a larger difference for that feature. Numeric differences are measured in standard deviations. Category mismatches use one-hot distance."
    )
    comparison_df = pd.DataFrame(comparison_rows)
    contribution_chart = px.bar(
        comparison_df,
        x="DCR contribution",
        y="Feature",
        orientation="h",
        hover_data=["Real value", "Synthetic value"],
        color_discrete_sequence=["#F59E0B"],
        title="Feature-by-feature differences for the selected pair",
    )
    contribution_chart.update_layout(
        height=max(360, 28 * len(comparison_rows)),
        xaxis_title="Contribution to DCR distance",
        yaxis_title="",
        showlegend=False,
        margin=dict(l=20, r=20, t=55, b=20),
    )
    st.plotly_chart(contribution_chart, use_container_width=True)
    st.markdown(
        """
            **A simple guide to the bars and DCR**

            * **Numeric feature:** `|real value - synthetic value| / typical spread`. For example, if the ages are 55 and 49, and the typical age spread is 14 years: `|55 - 49| / 14 ≈ 0.43`.
            * **Categorical feature:** same category gives `0`. Different categories give about `1.41` (`√2`) when both categories occur in the training data.
            * **Overall DCR:** `√(bar₁² + bar₂² + ... + barₙ²)`. The bars are combined using this formula, so they are not simply added.

            The numbers in this example are illustrative. The app calculates the values for the selected records.
            """
    )

    st.markdown("#### The two records")
    real_card, synthetic_card = st.columns(2)
    with real_card:
        with st.container(border=True):
            st.markdown(f"#### Real training row `#{matched_real_idx}`")
            for item in comparison_rows:
                st.markdown(
                    f"**{html.escape(item['Feature'])}**  \n`{html.escape(item['Real value'])}`"
                )
    with synthetic_card:
        with st.container(border=True):
            st.markdown(f"#### {model_choice} synthetic row `#{synthetic_idx}`")
            for item in comparison_rows:
                icon = "✅" if item["Status"] == "Same" else "🟠"
                st.markdown(
                    f"**{html.escape(item['Feature'])}** {icon}  \n`{html.escape(item['Synthetic value'])}`"
                )
