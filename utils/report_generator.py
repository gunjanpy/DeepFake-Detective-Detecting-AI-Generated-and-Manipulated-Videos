from datetime import datetime
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def generate_pdf_report(
    output_path: str | Path,
    video_name: str,
    frame_count: int,
    face_count: int,
    prediction: dict,
    model_name: str,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(str(output_path), pagesize=letter)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("DEEPFAKE DETECTIVE", styles["Title"]),
        Paragraph("Deep Learning Video Analysis Report", styles["Heading2"]),
        Spacer(1, 12),
        Paragraph(f"<b>Analysis date:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles["BodyText"]),
        Paragraph(f"<b>Uploaded video:</b> {video_name}", styles["BodyText"]),
        Paragraph(f"<b>Frames analysed:</b> {frame_count}", styles["BodyText"]),
        Paragraph(f"<b>Faces detected:</b> {face_count}", styles["BodyText"]),
        Spacer(1, 12),
        Paragraph("Video-Level Assessment", styles["Heading2"]),
        Paragraph(
            f"<b>Overall result:</b> {prediction['overall']} "
            f"(FAKE score: {prediction['fake_probability']:.4f}; "
            f"REAL score: {prediction['real_probability']:.4f})",
            styles["BodyText"],
        ),
        Paragraph(
            f"<b>Suspicious face detections:</b> "
            f"{prediction['suspicious_frames']} of {face_count}",
            styles["BodyText"],
        ),
        Paragraph(f"<b>Model:</b> {model_name}", styles["BodyText"]),
        Spacer(1, 12),
        Paragraph("Limitations", styles["Heading2"]),
        Paragraph(
            "This report presents a model-based assessment and does not establish "
            "authenticity or manipulation with certainty. Predictions can be affected "
            "by compression, lighting, face-detection failures, and domain shift.",
            styles["BodyText"],
        ),
    ]
    document.build(story)
    return output_path
