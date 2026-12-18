"""ReportLab PDF export service for trademark similarity analyses."""

from __future__ import annotations

import io
from datetime import UTC, datetime
from pathlib import Path

import cv2
from flask import current_app
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
)
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.models import UploadedImage
from app.services.pipeline_service import resolve_trademark_image_path
from app.services.upload_guard import safe_resolve_instance_path

DISCLAIMER_TEXT = (
    "DISCLAIMER: Similarity scores are technical visual, text, and Nice-class indicators only — "
    "NOT legal infringement determinations or legal advice. Always consult a qualified trademark "
    "attorney before making clearance or enforcement decisions."
)


def _render_annotated_preview(upload: UploadedImage, instance_dir: Path) -> io.BytesIO | None:
    src = safe_resolve_instance_path(instance_dir, upload.storage_path)
    if not src:
        return None
    bgr = cv2.imread(str(src))
    if bgr is None:
        return None
    for det in upload.detections:
        x1, y1 = int(det.bbox_x1), int(det.bbox_y1)
        x2, y2 = int(det.bbox_x2), int(det.bbox_y2)
        cv2.rectangle(bgr, (x1, y1), (x2, y2), (238, 211, 34), 3)  # cyan-ish BGR
        label = f"#{det.logo_index + 1} {det.predicted_brand} ({int(det.detection_confidence * 100)}%)"
        cv2.putText(
            bgr,
            label[:42],
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (238, 211, 34),
            2,
            cv2.LINE_AA,
        )
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return None
    return io.BytesIO(buf.tobytes())


def _rl_image_from_path(path: Path, max_w_mm: float = 42, max_h_mm: float = 34) -> RLImage | None:
    try:
        with Image.open(path) as img:
            w, h = img.size
            if w <= 0 or h <= 0:
                return None
            ratio = min((max_w_mm * mm) / w, (max_h_mm * mm) / h)
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="PNG")
            buf.seek(0)
            return RLImage(buf, width=w * ratio, height=h * ratio)
    except OSError:
        return None


def generate_analysis_pdf(upload: UploadedImage, is_demo_mode: bool) -> bytes:
    """Build a ReportLab PDF document containing annotated detections, scores, and disclaimers."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"MARKLENS AI Report #{upload.id}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "MarklensTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    sub_style = ParagraphStyle(
        "MarklensSub",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=8,
    )
    h2_style = ParagraphStyle(
        "MarklensH2",
        parent=styles["Heading2"],
        fontSize=12.5,
        textColor=colors.HexColor("#1E293B"),
        spaceBefore=10,
        spaceAfter=4,
    )
    disclaimer_style = ParagraphStyle(
        "MarklensDisclaimer",
        parent=styles["Normal"],
        fontSize=8.5,
        textColor=colors.HexColor("#7F1D1D"),
        backColor=colors.HexColor("#FEE2E2"),
        borderPadding=6,
        spaceAfter=10,
    )
    demo_style = ParagraphStyle(
        "MarklensDemo",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#78350F"),
        backColor=colors.HexColor("#FEF3C7"),
        borderPadding=6,
        spaceAfter=8,
    )

    story: list = []
    story.append(Paragraph("MARKLENS AI — Trademark Similarity Analysis Report", title_style))
    generated_str = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    story.append(
        Paragraph(
            f"Report ID: ML-{upload.id:05d} | Uploaded File: {upload.original_filename} | "
            f"Generated: {generated_str}",
            sub_style,
        )
    )

    if is_demo_mode or any(d.is_demo_output for d in upload.detections):
        story.append(
            Paragraph(
                "<b>DEMO MODE NOTICE:</b> Trained YOLOv8 logo weights were not loaded on this runtime. "
                "Localisation used the deterministic OpenCV contour fallback and SAMPLE catalog records.",
                demo_style,
            )
        )

    story.append(Paragraph(DISCLAIMER_TEXT, disclaimer_style))

    inst_dir = Path(current_app.instance_path)
    app_root = Path(current_app.root_path).parent

    preview_io = _render_annotated_preview(upload, inst_dir)
    if preview_io is not None:
        story.append(Paragraph("Uploaded Image & Detected Regions", h2_style))
        preview_w = 140 * mm
        aspect = upload.height / max(upload.width, 1)
        preview_h = min(90 * mm, preview_w * aspect)
        story.append(RLImage(preview_io, width=preview_w, height=preview_h))
        story.append(Spacer(1, 6))

    for det in upload.detections:
        story.append(
            Paragraph(
                f"Detected Logo #{det.logo_index + 1}: {det.predicted_brand} "
                f"(Detector Conf: {det.detection_confidence * 100:.1f}%, "
                f"ID Conf: {det.identification_confidence * 100:.1f}%)",
                h2_style,
            )
        )
        ocr_display = det.ocr_text if det.ocr_text else "None detected"
        story.append(
            Paragraph(
                f"Bounding Box: [{int(det.bbox_x1)}, {int(det.bbox_y1)}, {int(det.bbox_x2)}, {int(det.bbox_y2)}] px "
                f"| Extracted OCR Text: <b>{ocr_display}</b>",
                sub_style,
            )
        )

        # Side-by-side comparison thumbnail row (query crop vs top-1 trademark)
        crop_path = safe_resolve_instance_path(inst_dir, det.crop_path)
        top_match = det.similarity_matches[0] if det.similarity_matches else None
        top_tm_img = None
        if top_match and top_match.trademark:
            tm_path = resolve_trademark_image_path(top_match.trademark, app_root)
            if tm_path:
                top_tm_img = _rl_image_from_path(tm_path)
        crop_rl = _rl_image_from_path(crop_path) if crop_path else None
        if crop_rl or top_tm_img:
            pair_table = Table(
                [
                    ["Uploaded Query Crop", f"Top Match ({top_match.trademark.brand_name if top_match else 'None'})"],
                    [crop_rl or "N/A", top_tm_img or "N/A"],
                ],
                colWidths=[85 * mm, 85 * mm],
            )
            pair_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                        ("FONTSIZE", (0, 0), (-1, 0), 8.5),
                    ]
                )
            )
            story.append(pair_table)
            story.append(Spacer(1, 6))

        rows = [["Rank", "Brand (Reg No.)", "Nice", "Visual", "Text", "Class", "Combined", "Band"]]
        for sim in det.similarity_matches:
            tm = sim.trademark
            label = f"{tm.brand_name} ({tm.registration_number})"
            if tm.is_sample:
                label += " [SAMPLE]"
            rows.append(
                [
                    str(sim.rank),
                    label[:38],
                    tm.nice_classes,
                    f"{sim.visual_score * 100:.1f}%",
                    f"{sim.text_score * 100:.1f}%",
                    f"{sim.class_score * 100:.1f}%",
                    f"{sim.combined_score * 100:.1f}%",
                    sim.band,
                ]
            )

        if len(rows) > 1:
            table = Table(
                rows,
                colWidths=[11 * mm, 64 * mm, 16 * mm, 17 * mm, 16 * mm, 16 * mm, 20 * mm, 18 * mm],
            )
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTSIZE", (0, 0), (-1, -1), 8),
                        ("ALIGN", (0, 0), (0, -1), "CENTER"),
                        ("ALIGN", (3, 0), (-1, -1), "CENTER"),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ]
                )
            )
            story.append(table)
            story.append(Spacer(1, 8))

    doc.build(story)
    return buffer.getvalue()
