
import streamlit as st
import plotly.graph_objects as go
from PIL import Image
from datetime import datetime
import io

from src.models.predict import predict_xray, load_trained_model
from src.database import save_scan, get_scan_history
st.set_page_config(
    page_title="RadiaSense | Medical AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== DESIGN SYSTEM ====================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #111323;
    color: #F0EAFB;
}

[data-testid="stSidebar"] {
    background: #17192D;
    border-right: 1px solid #292B45;
}

[data-testid="stSidebar"] * {
    color: #F0EAFB;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

.hero {
    background: linear-gradient(115deg, #242044, #191B35 65%, #15333D);
    border: 1px solid #39345E;
    border-radius: 22px;
    padding: 32px;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 42px;
    font-weight: 800;
    margin-bottom: 5px;
    color: white;
    letter-spacing: -1.5px;
}

.hero p {
    color: #C5BDE0;
    font-size: 14px;
}

.eyebrow {
    color: #42D9D0;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
}

.metric-card {
    background: linear-gradient(145deg, #20223A, #191B2F);
    border: 1px solid #343650;
    border-radius: 16px;
    padding: 20px;
    min-height: 125px;
}

.metric-label {
    color: #AAA8C3;
    font-size: 12px;
}

.metric-value {
    color: #FFFFFF;
    font-size: 29px;
    font-weight: 800;
    margin-top: 8px;
}

.metric-note {
    color: #42D9D0;
    font-size: 11px;
    margin-top: 5px;
}

.section-title {
    color: #FFFFFF;
    font-size: 20px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 12px;
}

.panel {
    background: #1A1C32;
    border: 1px solid #30324D;
    border-radius: 17px;
    padding: 22px;
}

.info {
    background: #20213B;
    border-left: 3px solid #7957F5;
    padding: 13px;
    border-radius: 8px;
    color: #CFC9E5;
    font-size: 13px;
}

div.stButton > button {
    background: linear-gradient(100deg, #7957F5, #9878FF);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 20px;
    font-weight: 700;
    transition: 0.25s;
}

div.stButton > button:hover {
    background: linear-gradient(100deg, #967AFF, #42D9D0);
    color: #111323;
    transform: translateY(-2px);
}

[data-testid="stFileUploader"] {
    background: #20213A;
    border: 1px dashed #7957F5;
    border-radius: 14px;
    padding: 15px;
}

.stTabs [data-baseweb="tab"] {
    color: #C5A7FF;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ==================== SIDEBAR ====================

with st.sidebar:

    st.markdown("""
    <div style="padding:12px 4px 25px 4px;">
        <div style="font-size:27px;font-weight:800;color:white;">
            RADIA<span style="color:#A78BFA;">SENSE</span>
        </div>
        <div style="font-size:9px;letter-spacing:2px;color:#42D9D0;">
            INTELLIGENT IMAGING
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.caption("WORKSPACE")

    page = st.radio(
        "Navigation",
        [
            "Command Centre",
            "Scan Studio",
            "AI Analysis",
            "Neural Vision",
            "Clinical Insights",
            "Scan History",
            "Model Intelligence",
            "System Monitor"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("""
    <div class="info">
    ● Platform interface online<br>
    Educational AI prototype
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("RADIASENSE • VERSION 1.0")



# ==================== SESSION STATE ====================

if "scan_history" not in st.session_state:
    st.session_state.scan_history = []


# ==================== HERO ====================

st.markdown("""
<div class="hero">
    <div class="eyebrow">NEXT-GENERATION MEDICAL AI PLATFORM</div>
    <h1>See Beyond The Scan.</h1>
    <p>
    Explore medical imaging through intelligent analysis,
    explainable visualization and advanced imaging technology.
    </p>
</div>
""", unsafe_allow_html=True)


# ==================== METRIC COMPONENT ====================

def metric_card(label, value, note):

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


# ==================== COMMAND CENTRE ====================

if page == "Command Centre":

    st.markdown("## Command Centre")
    st.caption("Your central workspace for intelligent medical imaging.")

    a, b, c, d = st.columns(4)

    with a:
        metric_card("IMAGING WORKSPACE", "Ready", "Upload a scan to begin")

    with b:
        metric_card("AI ENGINE", "Active", "HOG + Linear SVM connected")

    with c:
        metric_card("3D VIEWER", "Ready", "Volumetric data supported")

    with d:
        metric_card("SYSTEM STATUS", "Online", "Interface operational")

    st.markdown(
        '<div class="section-title">Explore RadiaSense</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="panel">
            <div style="font-size:27px;">🩻</div>
            <h3>Scan Studio</h3>
            <p style="color:#AAA8C3;">
            Upload and explore X-ray and MRI images.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("""
        <div class="panel">
            <div style="font-size:27px;">🧠</div>
            <h3>Neural Vision</h3>
            <p style="color:#AAA8C3;">
            Explore explainability and visual AI concepts.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="panel">
            <div style="font-size:27px;">🔬</div>
            <h3>AI Analysis</h3>
            <p style="color:#AAA8C3;">
            Prepare imaging data for experimental AI analysis.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("""
        <div class="panel">
            <div style="font-size:27px;">📋</div>
            <h3>Clinical Insights</h3>
            <p style="color:#AAA8C3;">
            Organize draft reports and review information.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Platform information</div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div class="info">
    RadiaSense is an educational medical AI prototype.
    No medical diagnosis is produced by this interface.
    Future AI-generated outputs require qualified
    healthcare professional review.
    </div>
    """, unsafe_allow_html=True)


# ==================== SCAN STUDIO ====================

elif page == "Scan Studio":

    st.markdown("## Scan Studio")
    st.caption("Upload medical imaging files and explore them.")

    uploaded = st.file_uploader(
        "Upload an X-ray, MRI or medical imaging file",
        type=["png", "jpg", "jpeg", "dcm", "nii", "gz"]
    )

    if uploaded:

        filename = uploaded.name.lower()

        if filename.endswith((".png", ".jpg", ".jpeg")):

            try:

                image = Image.open(uploaded)

                left, right = st.columns([2, 1])

                with left:

                    st.markdown("### Image Viewer")

                    st.image(
                        image,
                        use_container_width=True
                    )

                with right:

                    st.markdown("### Image Information")

                    st.write("**File:**", uploaded.name)
                    st.write("**Dimensions:**", image.size)
                    st.write("**Format:**", image.format)
                    st.write("**Mode:**", image.mode)

                    st.info(
                        "This is a 2D image. You can inspect it, "
                        "but a single X-ray cannot provide genuine 3D depth."
                    )

            except Exception as e:

                st.error(f"Unable to open image: {e}")

        elif filename.endswith(".dcm"):

            try:

                import pydicom

                ds = pydicom.dcmread(uploaded)
                pixels = ds.pixel_array

                st.markdown("### DICOM Image Viewer")

                if pixels.ndim == 2:

                    st.image(
                        pixels,
                        clamp=True,
                        use_container_width=True
                    )

                    st.success("DICOM image loaded successfully.")

                    st.write("Image dimensions:", pixels.shape)

                    st.write(
                        "Modality:",
                        getattr(ds, "Modality", "Not specified")
                    )

                else:

                    st.warning(
                        "This DICOM contains multiple dimensions. "
                        "Additional series processing is required."
                    )

            except Exception as e:

                st.error(
                    "Could not read this DICOM file. "
                    "Check whether it is a valid image file."
                )

                st.caption(str(e))

        elif filename.endswith((".nii", ".nii.gz", ".gz")):

            try:

                import nibabel as nib
                import numpy as np

                volume = nib.load(
                    io.BytesIO(uploaded.getvalue())
                )

                data = volume.get_fdata()

                if data.ndim == 3:

                    st.success("3D medical volume loaded successfully.")

                    st.write("Volume dimensions:", data.shape)

                    slice_index = st.slider(
                        "Explore image slice",
                        min_value=0,
                        max_value=data.shape[2] - 1,
                        value=data.shape[2] // 2
                    )

                    st.image(
                        data[:, :, slice_index],
                        clamp=True,
                        caption=f"Slice {slice_index}",
                        use_container_width=True
                    )

                    st.markdown("### Interactive 3D Volume Viewer")

                    stride = max(1, max(data.shape) // 35)

                    small = data[
                        ::stride,
                        ::stride,
                        ::stride
                    ]

                    threshold = float(
                        np.percentile(small, 75)
                    )

                    x, y, z = np.indices(small.shape)

                    fig = go.Figure(
                        data=go.Isosurface(
                            x=x.flatten(),
                            y=y.flatten(),
                            z=z.flatten(),
                            value=small.flatten(),
                            isomin=threshold,
                            isomax=float(np.max(small)),
                            surface_count=3,
                            colorscale=[
                                [0, "#7957F5"],
                                [0.5, "#42D9D0"],
                                [1, "#E8DFFF"]
                            ],
                            caps=dict(
                                x_show=False,
                                y_show=False,
                                z_show=False
                            )
                        )
                    )

                    fig.update_layout(
                        paper_bgcolor="#1A1C32",
                        font_color="white",
                        height=550,
                        margin=dict(
                            l=0,
                            r=0,
                            t=20,
                            b=0
                        ),
                        scene=dict(
                            bgcolor="#1A1C32",
                            aspectmode="data",
                            xaxis_visible=False,
                            yaxis_visible=False,
                            zaxis_visible=False
                        )
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    st.caption(
                        "Drag to rotate the 3D visualization. "
                        "Scroll to zoom. This is an exploratory "
                        "volume visualization, not a validated "
                        "anatomical segmentation."
                    )

                else:

                    st.warning(
                        "Please upload a 3D medical volume."
                    )

            except Exception as e:

                st.error(
                    "Unable to load this volume. "
                    "Please check the file."
                )

                st.caption(str(e))

    else:

        st.markdown("""
        <div class="panel" style="text-align:center;padding:45px;">
            <div style="font-size:55px;">🩻</div>
            <h3>Imaging Workspace</h3>
            <p style="color:#AAA8C3;">
            Upload a supported image or volumetric scan to begin exploring.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### Supported formats")
        st.write("PNG · JPG · JPEG · DICOM · NIfTI")


# ==================== AI ANALYSIS ====================

elif page == "AI Analysis":

    st.markdown("## AI Analysis")
    st.caption("Experimental chest X-ray classification workspace.")

    st.markdown("""
    <div class="panel">
        <h3>RadiaSense Classification Engine</h3>
        <p style="color:#AAA8C3;">
        Upload a chest X-ray image to run the locally trained
        HOG + Linear SVM research prototype.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.warning(
        "Educational research prototype only. This tool is not validated "
        "for clinical use, cannot diagnose pneumonia, and must not guide "
        "treatment or delay professional medical care."
    )

    uploaded_xray = st.file_uploader(
        "Upload a chest X-ray image",
        type=["png", "jpg", "jpeg"],
        key="ai_xray_uploader",
        help="Use a chest X-ray image in PNG or JPEG format."
    )

    if uploaded_xray is not None:
        try:
            image = Image.open(uploaded_xray).convert("RGB")

            preview_col, details_col = st.columns([1.5, 1])

            with preview_col:
                st.markdown("### X-ray Preview")
                st.image(image, use_container_width=True)

            with details_col:
                st.markdown("### Image Details")
                st.write("**File:**", uploaded_xray.name)
                st.write("**Dimensions:**", f"{image.width} × {image.height}")
                st.write("**Format:**", uploaded_xray.type or "Image")

                st.markdown(
                    '<div class="info">The classifier was trained on a '
                    'small educational dataset of 200 images. Results may '
                    'not generalize to other scanners, populations or '
                    'image sources.</div>',
                    unsafe_allow_html=True
                )

            if st.button("Run Experimental AI Analysis", type="primary",
                         use_container_width=True):
                with st.spinner("Analyzing image features..."):
                    try:
                        result = predict_xray(image)

                        record = {
                            "time": datetime.now().strftime("%d %b %Y, %I:%M:%S %p"),
                            "filename": uploaded_xray.name,
                            "prediction": result["prediction"],
                            "confidence": result["confidence"]
                        }
                        st.session_state.scan_history.insert(0, record)

                        st.session_state.latest_prediction = result
                        st.session_state.latest_filename = uploaded_xray.name

                    except Exception as error:
                        st.error(f"Analysis could not be completed: {error}")

            result = st.session_state.get("latest_prediction")
            latest_filename = st.session_state.get("latest_filename")

            if result and latest_filename == uploaded_xray.name:
                st.markdown("---")
                st.markdown("### Experimental Model Output")

                prediction = result["prediction"]
                confidence = result["confidence"]

                result_col, confidence_col = st.columns(2)

                with result_col:
                    st.metric("Predicted class", prediction)

                with confidence_col:
                    st.metric("Model confidence", f"{confidence:.2f}%")

                if prediction == "PNEUMONIA":
                    st.warning(
                        "The model classified this image as PNEUMONIA. "
                        "This is an experimental model output, not a diagnosis."
                    )
                else:
                    st.info(
                        "The model classified this image as NORMAL. "
                        "This does not rule out disease or replace clinical review."
                    )

                st.markdown("#### Class probability scores")
                for class_name, probability in result["probabilities"].items():
                    st.write(f"**{class_name.title()}** — {probability:.2f}%")
                    st.progress(min(max(probability / 100, 0.0), 1.0))

                st.caption(f"Model: {result['model']}")
                st.caption(result["disclaimer"])

                report_text = (
                    "RADIASENSE — EXPERIMENTAL IMAGE CLASSIFICATION REPORT\\n"
                    f"File: {uploaded_xray.name}\\n"
                    f"Date: {datetime.now().strftime('%d %B %Y, %I:%M %p')}\\n"
                    f"Predicted class: {prediction}\\n"
                    f"Model confidence: {confidence:.2f}%\\n"
                    f"Class probabilities: {result['probabilities']}\\n"
                    "Model: HOG + Linear SVM\\n"
                    "LIMITATION: Educational prototype only; not a medical diagnosis. "
                    "Not validated for clinical use.\\n"
                )

                st.download_button(
                    "Download Experimental Report",
                    data=report_text,
                    file_name="radiasense_experimental_report.txt",
                    mime="text/plain"
                )

        except Exception as error:
            st.error(f"Unable to read this image: {error}")

    st.markdown("---")
    st.markdown("### Model Evaluation Snapshot")

    m1, m2, m3 = st.columns(3)
    with m1:
        metric_card("VALIDATION ACCURACY", "92.5%", "40 validation images")
    with m2:
        metric_card("TEST ACCURACY", "90.0%", "20 test images")
    with m3:
        metric_card("TRAINING IMAGES", "140", "Normal + Pneumonia")

    st.caption(
        "These are results from the current small held-out dataset. "
        "The test set contains only 20 images; the figures are preliminary "
        "and are not evidence of clinical performance."
    )


# ==================== NEURAL VISION ====================

elif page == "Neural Vision":

    st.markdown("## Neural Vision")

    st.caption("Explore explainable AI visualization.")

    st.markdown("""
    <div class="panel">
        <h3>Image Feature Exploration</h3>
        <p style="color:#AAA8C3;">
        The current HOG + SVM model uses image edge and texture
        descriptors. It does not produce neural-network attention
        maps or Grad-CAM heatmaps.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.info(
        "Grad-CAM is not compatible with the current HOG + SVM model. "
        "This workspace is reserved for future explainability tools."
    )

    st.markdown("### Current model details")

    st.write("- Grayscale image preprocessing")
    st.write("- 128 × 128 feature input")
    st.write("- Histogram of Oriented Gradients (HOG)")
    st.write("- Linear Support Vector Machine classifier")


# ==================== CLINICAL INSIGHTS ====================

elif page == "Clinical Insights":

    st.markdown("## Clinical Insights")

    st.caption("Structured report workspace.")

    st.markdown("""
    <div class="panel">
        <h3>Report Generation Workspace</h3>
        <p style="color:#AAA8C3;">
        This workspace will organize draft reports produced
        by our experimental report-generation model.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.info("No clinical report has been generated yet.")

    st.markdown("### Planned report sections")

    st.write("- Examination information")
    st.write("- Image observations")
    st.write("- Experimental model output")
    st.write("- Limitations")
    st.write("- Clinician review status")


# ==================== SCAN HISTORY ====================

elif page == "Scan History":

    st.markdown("## Scan History")

    st.caption("Workspace activity and scan records.")

    st.info(
        "Only experimental predictions made during this active session "
        "are listed here. Images are not permanently stored."
    )

    st.markdown("### Recent AI analyses")

    if st.session_state.scan_history:
    
        for item in st.session_state.scan_history:
            with st.container(border=True):
                col_a, col_b, col_c = st.columns([2, 1, 1])
                with col_a:
                    st.write(f"**{item['filename']}**")
                    st.caption(item["time"])
                with col_b:
                    st.write(item["prediction"])
                with col_c:
                    st.write(f"{item['confidence']:.2f}%")
    else:
        st.caption("No AI analyses have been run in this session yet.")

    st.markdown("### Session information")
    st.write(
        "Current session:",
        datetime.now().strftime("%d %B %Y, %I:%M %p")
    )


# ==================== MODEL INTELLIGENCE ====================

elif page == "Model Intelligence":

    st.markdown("## Model Intelligence")

    st.caption("Model development and evaluation workspace.")

    st.markdown("### Current model architecture")

    st.markdown("""
    | Component | Purpose | Status |
    |---|---|---|
    | HOG feature extraction | Extract image texture and edge features | Active |
    | Linear SVM | Normal / Pneumonia classification | Trained |
    | Scikit-learn pipeline | Feature scaling and classification | Active |
    | Grad-CAM | Deep-network explainability | Not supported by current model |
    | Report export | Download experimental output | Active |
    """)

    st.markdown("### Recorded evaluation")
    eval_a, eval_b = st.columns(2)
    with eval_a:
        metric_card("VALIDATION ACCURACY", "92.5%", "40 images")
    with eval_b:
        metric_card("TEST ACCURACY", "90.0%", "20 images")

    st.warning(
        "The model was trained on 140 images and evaluated on only 20 test "
        "images. These preliminary results are not clinically validated and "
        "must not be interpreted as diagnostic performance."
    )


# ==================== SYSTEM MONITOR ====================

elif page == "System Monitor":

    st.markdown("## System Monitor")

    st.caption("Application environment and operational information.")

    a, b = st.columns(2)

    with a:

        st.markdown("""
        <div class="panel">
            <h3>Application</h3>
            <p style="color:#42D9D0;">● Running</p>
            <p style="color:#AAA8C3;">
            Streamlit interface active
            </p>
        </div>
        """, unsafe_allow_html=True)

    with b:

        st.markdown("""
        <div class="panel">
            <h3>AI Services</h3>
            <p style="color:#42D9D0;">
            ● Model connected
            </p>
            <p style="color:#AAA8C3;">
            HOG + Linear SVM prediction module active
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Technology stack")

    st.write(
        "Python · Streamlit · Plotly · Scikit-learn · scikit-image"
    )

    st.write(
        "DICOM · NIfTI · NumPy · Medical image processing"
    )


# ==================== FOOTER ====================

st.markdown("---")

st.markdown("""
<div style="text-align:center;color:#77768F;font-size:11px;padding:10px;">
RADIASENSE © 2026 · EXPLAINABLE MEDICAL AI<br>
Educational prototype — Not intended for clinical diagnosis.
</div>
""", unsafe_allow_html=True)
