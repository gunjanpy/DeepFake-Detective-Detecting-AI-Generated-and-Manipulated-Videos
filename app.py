import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    DATASET_DIR,
    EXTRACTED_FRAMES_DIR,
    REPORTS_DIR,
    SAVED_MODELS_DIR,
)
from preprocessing.face_detector import FaceDetector
from preprocessing.video_processor import process_video
from utils.helpers import count_images, save_rgb_frame
from utils.report_generator import generate_pdf_report


st.set_page_config(
    page_title="DEEPFAKE DETECTIVE",
    page_icon=":shield:",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(135deg, #07111f 0%, #0d1b2a 100%); }
    h1, h2, h3, p, label, span { color: #e8f1ff; }
    .metric-card {
        padding: 1rem; border: 1px solid #1f4e79; border-radius: 12px;
        background: rgba(10, 37, 64, 0.72);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.title("DEEPFAKE DETECTIVE")
page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Video Analysis", "Frame Analysis", "Model Performance", "About"],
)


def show_dashboard():
    st.title("DEEPFAKE DETECTIVE")
    st.caption("AI-powered detection of deepfake and manipulated video")
    c1, c2, c3 = st.columns(3)
    c1.metric("Architecture", "CNN + MobileNetV2")
    c2.metric("Input", "128 x 128 faces")
    c3.metric("Output", "REAL / FAKE")
    st.markdown(
        """
        ### System Overview
        1. Representative frames are sampled from the uploaded video.
        2. OpenCV detects and crops facial regions.
        3. The trained binary classifier evaluates every detected face.
        4. Face predictions are averaged to produce a model-based video assessment.
        """
    )

    counts = {}
    for split in ("train", "validation", "test"):
        counts[split] = {
            "REAL": count_images(DATASET_DIR / split / "real"),
            "FAKE": count_images(DATASET_DIR / split / "fake"),
        }
    rows = [
        {"Split": split, "Class": cls, "Images": value}
        for split, values in counts.items()
        for cls, value in values.items()
    ]
    if rows:
        st.subheader("Dataset Distribution")
        fig = px.bar(pd.DataFrame(rows), x="Split", y="Images", color="Class", barmode="group")
        st.plotly_chart(fig, use_container_width=True)


def analyze_video():
    st.title("Video Analysis")
    uploaded = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])
    interval = st.slider("Frame interval (frames)", 10, 120, 30)
    max_frames = st.slider("Maximum sampled frames", 5, 60, 30)

    if uploaded:
        st.video(uploaded)
        if st.button("Analyze Video", type="primary"):
            try:
                from models.predict import (
                    ModelNotTrainedError,
                    aggregate_frame_predictions,
                    load_model,
                    predict_faces,
                )
                model, model_path = load_model()
            except ModelNotTrainedError as error:
                st.error(str(error))
                st.info("Train a model before performing video analysis.")
                return

            with tempfile.TemporaryDirectory() as temp_dir:
                video_path = Path(temp_dir) / uploaded.name
                video_path.write_bytes(uploaded.getvalue())
                progress = st.progress(0, text="Extracting and analysing faces...")
                try:
                    processed = process_video(
                        video_path,
                        frame_interval=interval,
                        max_frames=max_frames,
                    )
                    progress.progress(45, text="Running trained model...")
                    face_scores = predict_faces(model, processed.faces)
                    if not face_scores:
                        progress.progress(100)
                        st.warning("No faces were detected. Try another video or adjust the sampling settings.")
                        return
                    prediction = aggregate_frame_predictions(face_scores)
                    progress.progress(100, text="Analysis complete")

                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Overall", prediction["overall"])
                    c2.metric("REAL", f"{prediction['real_probability']:.1%}")
                    c3.metric("FAKE", f"{prediction['fake_probability']:.1%}")
                    c4.metric("Faces Detected", len(processed.faces))

                    st.session_state["analysis"] = {
                        "processed": processed,
                        "scores": face_scores,
                        "prediction": prediction,
                        "model_name": model_path.name,
                        "video_name": uploaded.name,
                    }

                    chart = pd.DataFrame(
                        {
                            "Face": [f"Face {i + 1}" for i in range(len(face_scores))],
                            "FAKE score": face_scores,
                        }
                    )
                    st.plotly_chart(
                        px.bar(chart, x="Face", y="FAKE score", range_y=[0, 1]),
                        use_container_width=True,
                    )

                    report_path = generate_pdf_report(
                        REPORTS_DIR / f"{Path(uploaded.name).stem}_analysis.pdf",
                        uploaded.name,
                        len(processed.frame_images),
                        len(processed.faces),
                        prediction,
                        model_path.name,
                    )
                    st.download_button(
                        "Download PDF Report",
                        data=report_path.read_bytes(),
                        file_name=report_path.name,
                        mime="application/pdf",
                    )
                except Exception as error:
                    progress.progress(100)
                    st.error(f"Analysis failed: {error}")


def show_frames():
    st.title("Frame Analysis")
    analysis = st.session_state.get("analysis")
    if not analysis:
        st.info("Analyze a video first.")
        return
    processed = analysis["processed"]
    scores = analysis["scores"]
    detector = FaceDetector()

    for face_index, face in enumerate(processed.faces):
        score = scores[face_index]
        label = "FAKE" if score >= 0.5 else "REAL"
        cols = st.columns(2)
        with cols[0]:
            st.image(face, caption=f"Face {face_index + 1}: {label} ({score:.1%} FAKE)")
        with cols[1]:
            st.progress(score, text=f"FAKE probability: {score:.1%}")


def show_performance():
    st.title("Model Performance")
    evaluation_dir = PROJECT_ROOT / "outputs" / "evaluation"
    metric_files = sorted(evaluation_dir.glob("*_metrics.json")) if evaluation_dir.exists() else []
    if not metric_files:
        st.info("No evaluation metrics found. Train and evaluate a model first.")
        st.code(
            "python -m models.train_model --model both\n"
            "python -m evaluation.evaluate_model --model saved_models/mobilenet_v2.keras",
            language="bash",
        )
        return

    for metric_file in metric_files:
        data = json.loads(metric_file.read_text())
        st.subheader(metric_file.stem.replace("_metrics", "").replace("_", " ").title())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{data['accuracy']:.3f}")
        c2.metric("Precision", f"{data['precision']:.3f}")
        c3.metric("Recall", f"{data['recall']:.3f}")
        c4.metric("F1", f"{data['f1']:.3f}")
        cm = data["confusion_matrix"]
        st.image(str(evaluation_dir / f"{metric_file.stem.replace('_metrics', '')}_confusion_matrix.png"))
        st.image(str(evaluation_dir / f"{metric_file.stem.replace('_metrics', '')}_roc.png"))


def show_about():
    st.title("About the Project")
    st.markdown(
        """
        ### Problem
        Deepfakes can manipulate facial identity and create misleading media.

        ### Approach
        A custom CNN and MobileNetV2 transfer-learning model are trained on
        labelled real and fake facial images. Video inference uses representative
        frames and an average of sigmoid face scores.

        ### Limitations
        - Requires sufficiently representative training data.
        - Face occlusion and compression can reduce reliability.
        - Sigmoid scores are model outputs, not calibrated real-world probabilities.
        - The result is a model-based assessment, not definitive proof.
        """
    )


if page == "Dashboard":
    show_dashboard()
elif page == "Video Analysis":
    analyze_video()
elif page == "Frame Analysis":
    show_frames()
elif page == "Model Performance":
    show_performance()
else:
    show_about()
