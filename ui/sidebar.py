import pandas as pd
import streamlit as st

from ml_core import get_candidate_target_columns, load_adult_dataset


@st.cache_data
def get_default_data() -> pd.DataFrame:
    return load_adult_dataset()


def render_sidebar():
    """Render dataset and experiment controls, then return the selected configuration."""
    with st.sidebar:
        st.header("1. Dataset Source")
        data_mode = st.radio(
            "Choose input dataset:",
            options=["UCI Adult Census (Built-in)", "Upload Custom CSV"],
            index=0,
        )

        if data_mode == "UCI Adult Census (Built-in)":
            df = get_default_data()
            dataset_label = "UCI Adult Census"
            target_col = "income"
            st.caption(f"Loaded **{len(df):,}** cleaned rows · Target: `{target_col}`")
        else:
            uploaded_file = st.file_uploader(
                "Upload your tabular CSV file",
                type=["csv"],
                help="Upload any tabular CSV with at least 40 rows and a categorical/classification target column.",
            )
            if uploaded_file is not None:
                raw_df = pd.read_csv(uploaded_file)
                df = raw_df.dropna().reset_index(drop=True)
                dropped_rows = len(raw_df) - len(df)
                dataset_label = uploaded_file.name

                if dropped_rows > 0:
                    st.caption(f"Removed {dropped_rows} rows with missing values.")

                if len(df) < 40:
                    st.error("Uploaded CSV must have at least 40 complete rows.")
                    st.stop()

                candidate_targets = get_candidate_target_columns(df)
                if not candidate_targets:
                    st.info(
                        "No target column is available because none has between 2 and 25 distinct values. Upload a dataset with a classification target in this range."
                    )
                    st.stop()

                default_idx = len(candidate_targets) - 1
                target_col = st.selectbox(
                    "Select classification target column (for TSTR):",
                    options=candidate_targets,
                    index=default_idx,
                    help="The downstream Random Forest classifier will predict this column.",
                )
                st.caption(f"Loaded **{len(df):,}** rows · {df.shape[1]} columns")
            else:
                st.info("Upload a CSV file above, or switch back to the built-in UCI Adult dataset.")
                st.stop()

        st.divider()
        st.header("2. Experiment Parameters")
        max_rows = min(5000, len(df))
        min_rows = min(100, max_rows)
        sample_size = st.slider(
            "Sample Size (rows)",
            min_value=min_rows,
            max_value=max_rows,
            value=min(1000, max_rows),
            step=50 if max_rows < 500 else 100,
            help="70% is used to fit the synthesizers. The remaining 30% is held out as the real test set.",
        )
        ctgan_epochs = st.slider(
            "CTGAN Training Epochs",
            min_value=20,
            max_value=200,
            value=50,
            step=10,
            help="More epochs improve CTGAN convergence at the cost of longer CPU runtime.",
        )
        run_clicked = st.button(
            "Run Synthesis & Evaluation", type="primary", use_container_width=True
        )
    return df, dataset_label, target_col, sample_size, ctgan_epochs, run_clicked
