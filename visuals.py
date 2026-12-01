import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def plot_tradeoff_scatter(trtr: dict, gc: dict, ctgan: dict) -> go.Figure:
    """Compare downstream utility with distance to the nearest real record."""
    plot_df = pd.DataFrame(
        [
            {
                "Model": "Real Data Baseline (TRTR)",
                "Mean DCR": 0.0,
                "Utility (Accuracy %)": trtr["accuracy"] * 100,
                "F1 Score (%)": trtr["f1"] * 100,
                "Note": "Real records have zero distance to themselves",
            },
            {
                "Model": "Gaussian Copula",
                "Mean DCR": gc["dcr"]["mean"],
                "Utility (Accuracy %)": gc["tstr"]["accuracy"] * 100,
                "F1 Score (%)": gc["tstr"]["f1"] * 100,
                "Note": "Parametric statistical copula",
            },
            {
                "Model": "CTGAN",
                "Mean DCR": ctgan["dcr"]["mean"],
                "Utility (Accuracy %)": ctgan["tstr"]["accuracy"] * 100,
                "F1 Score (%)": ctgan["tstr"]["f1"] * 100,
                "Note": "Conditional tabular GAN",
            },
        ]
    )

    fig = px.scatter(
        plot_df,
        x="Mean DCR",
        y="Utility (Accuracy %)",
        color="Model",
        text="Model",
        hover_data=["F1 Score (%)", "Note"],
        size=[18, 22, 22],
        color_discrete_map={
            "Real Data Baseline (TRTR)": "#94A3B8",
            "Gaussian Copula": "#10B981",
            "CTGAN": "#6366F1",
        },
    )
    fig.update_traces(textposition="top center", textfont=dict(size=12))
    fig.add_hline(
        y=trtr["accuracy"] * 100,
        line_dash="dash",
        line_color="#94A3B8",
        annotation_text="Real Baseline Accuracy (TRTR)",
        annotation_position="bottom right",
    )
    fig.update_layout(
        title="Model Utility and Distance to Real Records",
        xaxis_title="Mean DCR to Nearest Real Training Record",
        yaxis_title="Utility — Downstream Classifier Accuracy (% ↑)",
        yaxis=dict(range=[40, 100]),
        showlegend=False,
        height=400,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def plot_dcr_distributions(gc_dcr: dict, ctgan_dcr: dict) -> go.Figure:
    """Overlapping histogram of Distance to Closest Record (DCR) values."""
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=gc_dcr["distances"],
            name=f"Gaussian Copula (Mean: {gc_dcr['mean']:.2f})",
            opacity=0.65,
            marker_color="#10B981",
            nbinsx=35,
        )
    )
    fig.add_trace(
        go.Histogram(
            x=ctgan_dcr["distances"],
            name=f"CTGAN (Mean: {ctgan_dcr['mean']:.2f})",
            opacity=0.65,
            marker_color="#6366F1",
            nbinsx=35,
        )
    )
    fig.add_vline(
        x=gc_dcr["p05"],
        line_dash="dot",
        line_color="#059669",
        annotation_text=f"GC 5th pct: {gc_dcr['p05']:.2f}",
        annotation_position="top left",
    )
    fig.add_vline(
        x=ctgan_dcr["p05"],
        line_dash="dot",
        line_color="#4F46E5",
        annotation_text=f"CTGAN 5th pct: {ctgan_dcr['p05']:.2f}",
        annotation_position="top right",
    )
    fig.update_layout(
        barmode="overlay",
        title="DCR Distance Distribution (Values Near 0 = Very Close Matches)",
        xaxis_title="Euclidean Distance to Nearest Real Record",
        yaxis_title="Synthetic Record Count",
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=65, b=20),
    )
    return fig


def plot_correlation_heatmap(corr_matrix: pd.DataFrame, title: str) -> go.Figure:
    """Render a clean annotated correlation matrix heatmap."""
    fig = px.imshow(
        corr_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    fig.update_layout(
        title=title,
        height=360,
        margin=dict(l=10, r=10, t=45, b=10),
        coloraxis_showscale=False,
    )
    return fig


def plot_feature_distribution(
    real_df: pd.DataFrame,
    gc_df: pd.DataFrame,
    ctgan_df: pd.DataFrame,
    column: str,
) -> go.Figure:
    """Plot normalized categorical bar chart or overlaid histogram for numerical features."""
    is_numeric = pd.api.types.is_numeric_dtype(real_df[column])

    if is_numeric:
        fig = go.Figure()
        for name, data, color in [
            ("Real Train", real_df[column], "#64748B"),
            ("Gaussian Copula", gc_df[column], "#10B981"),
            ("CTGAN", ctgan_df[column], "#6366F1"),
        ]:
            fig.add_trace(
                go.Histogram(
                    x=data,
                    name=name,
                    histnorm="probability density",
                    opacity=0.55,
                    marker_color=color,
                    nbinsx=30,
                )
            )
        fig.update_layout(
            barmode="overlay",
            title=f"Continuous Density Comparison: '{column}'",
            xaxis_title=column,
            yaxis_title="Probability Density",
            height=400,
            margin=dict(l=20, r=20, t=50, b=20),
        )
        return fig

    dist_df = pd.DataFrame(
        {
            "Real Train": real_df[column].value_counts(normalize=True),
            "Gaussian Copula": gc_df[column].value_counts(normalize=True),
            "CTGAN": ctgan_df[column].value_counts(normalize=True),
        }
    ).fillna(0)

    dist_long = (
        dist_df.reset_index()
        .rename(columns={"index": column})
        .melt(id_vars=column, var_name="Dataset", value_name="Proportion")
    )

    fig = px.bar(
        dist_long,
        x=column,
        y="Proportion",
        color="Dataset",
        barmode="group",
        color_discrete_map={
            "Real Train": "#64748B",
            "Gaussian Copula": "#10B981",
            "CTGAN": "#6366F1",
        },
    )
    fig.update_layout(
        title=f"Categorical Distribution Comparison: '{column}'",
        yaxis_tickformat=".0%",
        height=400,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig
