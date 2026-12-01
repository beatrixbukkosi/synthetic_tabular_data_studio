import streamlit as st


def render(results, gc, ctgan):
    st.subheader("Inspect & Export Generated Synthetic Records")
    sub_gc, sub_ctgan, sub_real = st.tabs(
        ["Gaussian Copula Synthetic Data", "CTGAN Synthetic Data", "Real Training Sample"]
    )

    with sub_gc:
        st.dataframe(gc["data"].head(100), use_container_width=True)
        st.download_button(
            label="Download Full Gaussian Copula CSV",
            data=gc["data"].to_csv(index=False).encode("utf-8"),
            file_name="synthetic_gaussian_copula.csv",
            mime="text/csv",
        )

    with sub_ctgan:
        st.dataframe(ctgan["data"].head(100), use_container_width=True)
        st.download_button(
            label="Download Full CTGAN CSV",
            data=ctgan["data"].to_csv(index=False).encode("utf-8"),
            file_name="synthetic_ctgan.csv",
            mime="text/csv",
        )

    with sub_real:
        st.dataframe(results["real_train"].head(100), use_container_width=True)
