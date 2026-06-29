import streamlit as st
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pyreadr
from scipy.signal import savgol_filter
from scipy.sparse import linalg, diags

# =================================================================
# ⚙️ CONFIGURATION & WEBPAGE SETTING
# =================================================================
st.set_page_config(page_title="FTIR Spectral Analyzer", layout="wide")
st.title("FTIR Local Processing Hub")
st.write("Upload your on-site spectrum (.dpt/.csv) to match with the reference database.")

# Define local paths for the database (Adjust paths if running locally)
library_path = 'ftir_library.rds'
metadata_path = 'ftir_metadata.rds'

# Baseline Correction Function
def baseline_als(y, lam, p, niter=10):
    L = len(y)
    D = diags([1, -2, 1], [0, 1, 2], shape=(L-2, L))
    w = np.ones(L)
    DTD = lam * D.T.dot(D) 
    for i in range(niter):
        W = diags([w], [0], shape=(L, L))
        Z = W + DTD
        z = linalg.spsolve(Z, w*y)
        w = p * (y > z) + (1-p) * (y < z)
    return z

def calculate_cosine_similarity(v1, v2):
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    return dot_product / (norm_v1 * norm_v2) if norm_v1 != 0 and norm_v2 != 0 else 0

# =================================================================
# 📥 FILE UPLOAD SECTION
# =================================================================
uploaded_file = st.file_uploader("📂 Choose your on-site spectrum file (.dpt or .csv)", type=["dpt", "csv"])

if uploaded_file is not None:
    try:
        # Check if database files exist in the same directory
        if not os.path.exists(library_path) or not os.path.exists(metadata_path):
            st.error("❌ Database files (ftir_library.rds / ftir_metadata.rds) not found in the repository folder!")
            st.stop()

        # Read Uploaded Spectrum
        df = pd.read_csv(uploaded_file, sep=',', names=['wavenumber', 'absorbance'], skiprows=0, engine='python')
        st.success(f"✅ Spectrum file loaded successfully! ({len(df)} data points)")

        x_sample = df['wavenumber'].values
        y_raw = df['absorbance'].values

        # Preprocessing Sample
        y_smoothed = savgol_filter(y_raw, window_length=15, polyorder=2)
        estimated_baseline = baseline_als(y_smoothed, lam=100000, p=0.001)
        y_corrected = np.clip(y_smoothed - estimated_baseline, 0, None)

        # Load Databases
        lib_content = pyreadr.read_r(library_path)
        library_df = lib_content[list(lib_content.keys())[0]]

        meta_content = pyreadr.read_r(metadata_path)
        metadata_df = pd.DataFrame(meta_content[list(meta_content.keys())[0]]).reset_index()

        # Linkage Setup
        target_show_col = 'spectrum_identity'
        if 'spectrum_identity' not in metadata_df.columns:
            for col in metadata_df.columns:
                if 'spectrum_identity' in col.lower():
                    target_show_col = col
                    break
        if target_show_col not in metadata_df.columns:
            target_show_col = 'index' if 'index' in metadata_df.columns else (metadata_df.columns[0] if len(metadata_df.columns) > 0 else 'text')

        id_to_spectrum_name = {}
        for _, row in metadata_df.iterrows():
            try:
                s_name = row['sample_name']
                val_to_show = str(row[target_show_col]).strip()
                id_to_spectrum_name[s_name] = val_to_show
                if float(s_name).is_integer():
                    id_to_spectrum_name[int(s_name)] = val_to_show
            except:
                pass

        # Matching Process
        match_results = []
        loaded_references = {}
        sample_sort_idx = np.argsort(x_sample)
        x_sample_sorted = x_sample[sample_sort_idx]
        unique_sample_names = library_df['sample_name'].unique()

        for s_name in unique_sample_names:
            try:
                clean_key = int(s_name) if float(s_name).is_integer() else s_name
                spectrum_identity = id_to_spectrum_name.get(clean_key, f"Unknown ID: {clean_key}")
                material_label = f"{spectrum_identity} (sample_name: {clean_key})"

                mat_df = library_df[library_df['sample_name'] == s_name]
                ref_wn_raw = mat_df['wavenumber'].values
                ref_abs_raw = mat_df['intensity'].values

                ref_sort_idx = np.argsort(ref_wn_raw)
                ref_wn_sorted = ref_wn_raw[ref_sort_idx]
                ref_abs_sorted = ref_abs_raw[ref_sort_idx]

                ref_y_interp_sorted = np.interp(x_sample_sorted, ref_wn_sorted, ref_abs_sorted)
                ref_y_interp = np.zeros_like(x_sample)
                ref_y_interp[sample_sort_idx] = ref_y_interp_sorted

                ref_smoothed = savgol_filter(ref_y_interp, window_length=15, polyorder=2)
                ref_baseline = baseline_als(ref_smoothed, lam=100000, p=0.001)
                ref_y_corrected = np.clip(ref_smoothed - ref_baseline, 0, None)

                loaded_references[material_label] = ref_y_corrected
                score = calculate_cosine_similarity(y_corrected, ref_y_corrected)
                match_results.append({
                    "Matched Spectrum": material_label,
                    "Matching Score (%)": round(score * 100, 2)
                })
            except:
                pass

        # UI Results Display
        if match_results:
            results_df = pd.DataFrame(match_results).sort_values(by="Matching Score (%)", ascending=False)
            top_hit = results_df.iloc[0]

            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.subheader("📊 Top 10 Matching Results")
                st.dataframe(results_df.head(10), use_container_width=True, hide_index=True)
                st.info(f"🎉 **Best Match:** {top_hit['Matched Spectrum']} ({top_hit['Matching Score (%)']}%)")

            with col2:
                st.subheader("📈 Spectral Visualization")
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.plot(x_sample, y_raw, color='gray', alpha=0.3, label='Raw Input Data')
                ax.plot(x_sample, y_corrected, color='blue', label='Cleaned Spectra', linewidth=2)
                
                best_match_label = top_hit['Matched Spectrum']
                if best_match_label in loaded_references:
                    ax.plot(x_sample, loaded_references[best_match_label], color='green', label=f"Best Match Ref", linewidth=1.5)

                ax.set_xlim(max(x_sample), min(x_sample)) # Inverse FTIR X-axis
                ax.set_xlabel('Wavenumber ($cm^{-1}$)')
                ax.set_ylabel('Absorbance')
                ax.grid(True, linestyle=':', alpha=0.6)
                ax.legend()
                st.pyplot(fig)
        else:
            st.error("No matching results found. Please check file structure.")

    except Exception as e:
        st.error(f"An error occurred: {e}")