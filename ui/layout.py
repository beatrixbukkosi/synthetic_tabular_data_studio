import streamlit as st


def render_page_header():
    """Apply the app theme and render the page title."""
    # --- CUSTOM STYLING ---
    st.markdown(
        """
        <style>
        .hero-box {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            padding: 1.5rem 2rem;
            border-radius: 12px;
            color: #f8fafc;
            margin-bottom: 1.2rem;
            border: 1px solid #334155;
        }
        .hero-box h1 { margin: 0; font-size: 1.9rem; color: #f8fafc; }
        .hero-box p { margin: 0.4rem 0 0 0; color: #cbd5e1; font-size: 1rem; }
        .info-card {
            background-color: #1e293b;
            border-left: 4px solid #10b981;
            padding: 1rem 1.2rem;
            border-radius: 6px;
            color: #f1f5f9;
            margin-bottom: 1rem;
        }
        .explain-box {
            background-color: #0f172a;
            border: 1px solid #334155;
            padding: 1.1rem 1.3rem;
            border-radius: 8px;
            color: #e2e8f0;
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero-box">
            <h1>🧬 Synthetic Tabular Data Studio</h1>
            <p>Upload any tabular CSV or use the built-in <b>UCI Adult Dataset</b> to benchmark <b>SDV Gaussian Copula</b> & <b>CTGAN</b> on ML Utility (TSTR) and Record Similarity (DCR).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
