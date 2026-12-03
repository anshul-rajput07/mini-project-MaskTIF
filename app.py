
import streamlit as st
import numpy as np
from PIL import Image
from io import BytesIO

from preprocessing import (
    load_thermal_image,
    enhance_thermal_image
)

# ---------- PAGE CONFIGURATION ----------
st.set_page_config(
    page_title="MaskTIF | Thermal Face Reconstruction",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------- CUSTOM DESIGN ----------
st.markdown("""
<style>
.stApp {
    background: #0c1220;
    color: #ffffff;
}

.block-container {
    max-width: 1200px;
    padding: 2rem 1.2rem;
}

.hero {
    background: linear-gradient(120deg, #172b43, #123d48);
    padding: 28px;
    border-radius: 18px;
    border: 1px solid #28566a;
    margin-bottom: 25px;
}

.brand {
    font-size: clamp(30px, 5vw, 46px);
    font-weight: 800;
    color: #5eead4;
}

.tagline {
    color: #c0d5e2;
    font-size: 15px;
}

.panel {
    background: #172235;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #2a3c55;
    margin-bottom: 15px;
}

.small-label {
    color: #9fb3c8;
    font-size: 13px;
}

.stButton button, .stDownloadButton button {
    width: 100%;
    border-radius: 10px;
    min-height: 45px;
    background: #0d9488;
    color: white;
    border: none;
}

div[data-testid="stMetric"] {
    background: #172235;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #2a3c55;
}

@media (max-width: 640px) {
    .block-container {
        padding: 1rem 0.7rem;
    }

    .hero {
        padding: 20px;
    }
}
</style>
""", unsafe_allow_html=True)


# ---------- HEADER ----------
st.markdown("""
<div class="hero">
    <div class="brand">🌡️ MaskTIF</div>

    <div class="tagline">
        AI-assisted Thermal Infrared Face Reconstruction
    </div>

    <p style="color:#d7e7ef; margin-top:15px;">
        Upload a masked thermal face image and explore
        AI-assisted visible-face reconstruction.
    </p>
</div>
""", unsafe_allow_html=True)


# ---------- SIDEBAR ----------
with st.sidebar:
    st.title("🌡️ MaskTIF")
    st.caption("Research Prototype")
    st.divider()

    st.write("**Project Modules**")
    st.write("1. Image Upload")
    st.write("2. Image Preprocessing")
    st.write("3. Face Detection")
    st.write("4. AI Reconstruction")
    st.write("5. Result Analysis")

    st.divider()
    st.caption("Current stage: Image preprocessing")


# ---------- IMAGE UPLOAD ----------
st.subheader("01 — Upload Thermal Image")

uploaded_file = st.file_uploader(
    "Choose a thermal face image",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    help="Upload a thermal infrared image containing a face."
)


if uploaded_file is not None:

    try:
        # Read uploaded image
        original = load_thermal_image(uploaded_file)

        # Apply preprocessing
        enhanced = enhance_thermal_image(original)

        st.success("Image uploaded and preprocessed successfully!")

        st.divider()

        # ---------- IMAGE COMPARISON ----------
        st.subheader("02 — Image Comparison")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Original Thermal Image")

            st.image(
                original,
                caption="Original uploaded image",
                use_container_width=True
            )

        with col2:
            st.markdown("#### Enhanced Thermal Image")

            st.image(
                enhanced,
                caption="CLAHE contrast enhancement",
                clamp=True,
                use_container_width=True
            )

        st.divider()

        # ---------- IMAGE INFORMATION ----------
        st.subheader("03 — Image Information")

        metric1, metric2, metric3 = st.columns(3)

        metric1.metric(
            "Image Width",
            f"{original.shape[1]} px"
        )

        metric2.metric(
            "Image Height",
            f"{original.shape[0]} px"
        )

        metric3.metric(
            "Color Channels",
            str(original.shape[2])
        )

        st.divider()

        # ---------- DOWNLOAD ----------
        st.subheader("04 — Download Processed Image")

        output = BytesIO()

        Image.fromarray(enhanced).save(
            output,
            format="PNG"
        )

        st.download_button(
            label="⬇️ Download Enhanced Image",
            data=output.getvalue(),
            file_name="masktif_enhanced.png",
            mime="image/png",
            use_container_width=True
        )

        st.divider()

        # ---------- RECONSTRUCTION STATUS ----------
        st.subheader("05 — AI Reconstruction")

        st.markdown("""
        <div class="panel">
            <h3 style="color:#5eead4;">
                Reconstruction Module
            </h3>

            <p style="color:#c0d5e2;">
                Image preprocessing is complete.
                The AI reconstruction model will be integrated
                in the next development stage.
            </p>

            <p>
                <b>Model Status:</b> Awaiting integration
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.info(
            "Contrast enhancement does not recover hidden facial "
            "features. The future AI model will generate a plausible "
            "estimate, not a verified reconstruction of the person's "
            "actual uncovered face."
        )

    except Exception as error:

        st.error(
            f"Image processing failed: {error}"
        )

else:

    # ---------- EMPTY STATE ----------
    st.markdown("""
    <div class="panel">
        <h3 style="color:#5eead4;">
            Ready for your image
        </h3>

        <p style="color:#9fb3c8;">
            Upload a masked thermal infrared face image
            to begin the preprocessing workflow.
        </p>

        <p style="color:#9fb3c8;">
            Supported formats: PNG, JPG, JPEG, BMP, TIFF
        </p>
    </div>
    """, unsafe_allow_html=True)


# ---------- FOOTER ----------
st.divider()

st.caption(
    "MaskTIF | Research Prototype | "
    "Thermal-to-Visible Face Reconstruction"
)
