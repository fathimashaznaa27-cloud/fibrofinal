"""Automated academic/research PDF report generation for FibroLens AI."""

from __future__ import annotations

import base64
import io
from datetime import datetime, timezone
from typing import Any
from xml.sax.saxutils import escape

from PIL import Image as PILImage

REPORT_DISCLAIMER = (
    "This report contains AI-generated image analysis results for academic and research "
    "purposes only. It is not a medical diagnosis and must not replace professional medical "
    "evaluation."
)


def _make_numbered_canvas_cls():
    from reportlab.lib import colors
    from reportlab.pdfgen import canvas

    class NumberedCanvas(canvas.Canvas):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._saved_page_states: list[dict[str, Any]] = []

        def showPage(self) -> None:
            self._saved_page_states.append(dict(self.__dict__))
            self._startPage()

        def save(self) -> None:
            total_pages = len(self._saved_page_states)
            for state in self._saved_page_states:
                self.__dict__.update(state)
                self._draw_footer(total_pages)
                super().showPage()
            super().save()

        def _draw_footer(self, page_count: int) -> None:
            page_width, _ = self._pagesize
            self.saveState()
            self.setStrokeColor(colors.HexColor("#EAE0DA"))
            self.setLineWidth(0.6)
            self.line(42, 34, page_width - 42, 34)
            self.setFont("Helvetica", 8)
            self.setFillColor(colors.HexColor("#6D6973"))
            self.drawString(
                42,
                22,
                "FibroLens AI · Academic Research Report (Not for Clinical Diagnosis)",
            )
            self.drawRightString(
                page_width - 42,
                22,
                f"Page {self._pageNumber} of {page_count}",
            )
            self.restoreState()

    return NumberedCanvas


def _decode_data_url_to_pil(data_url: str | None) -> PILImage.Image | None:
    if not data_url or not isinstance(data_url, str):
        return None
    if "," not in data_url:
        return None
    try:
        _, b64_part = data_url.split(",", 1)
        raw = base64.b64decode(b64_part)
        img = PILImage.open(io.BytesIO(raw))
        img.load()
        return img.convert("RGB")
    except Exception:
        return None


def _build_rl_image(
    data_url: str | None,
    *,
    max_width: float,
    max_height: float,
    fallback_text: str,
    styles: dict[str, Any],
):
    from reportlab.lib import colors
    from reportlab.lib.units import inch
    from reportlab.platypus import Image as RLImage
    from reportlab.platypus import Paragraph, Table, TableStyle

    pil_img = _decode_data_url_to_pil(data_url)
    if pil_img is None:
        box = Table(
            [[Paragraph(escape(fallback_text), styles["muted_center"])]],
            colWidths=[max_width],
            rowHeights=[min(max_height, 1.35 * inch)],
        )
        box.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FAF7F5")),
                    ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#DDD0C8")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        return box

    orig_w, orig_h = pil_img.size
    if orig_w <= 0 or orig_h <= 0:
        return Paragraph(escape(fallback_text), styles["muted_center"])

    scale = min(max_width / float(orig_w), max_height / float(orig_h))
    draw_w = max(12.0, orig_w * scale)
    draw_h = max(12.0, orig_h * scale)

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    return RLImage(buf, width=draw_w, height=draw_h)


def _format_score(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.4f}"


def generate_pdf_report(
    *,
    record: dict[str, Any],
    health: dict[str, Any] | None = None,
    original_image_data_url: str | None = None,
    robustness_result: dict[str, Any] | None = None,
    generated_at: datetime | None = None,
) -> tuple[bytes, str]:
    """Build a multi-page academic PDF report from real analysis results."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER, TA_LEFT
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import (
            KeepTogether,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "ReportLab is not installed on the Python backend. Install dependencies with "
            "`pip install -r backend/requirements.txt`."
        ) from exc

    if not record.get("suitable"):
        raise ValueError(
            "PDF reports can only be generated after a successful suitable ultrasound analysis."
        )

    now = generated_at or datetime.now(timezone.utc)
    date_slug = now.strftime("%Y-%m-%d")
    report_filename = f"FibroLens_Report_{date_slug}.pdf"

    burgundy = colors.HexColor("#6D1D38")
    blush_bg = colors.HexColor("#FDF5F7")
    ivory_bg = colors.HexColor("#FAF7F5")
    border_col = colors.HexColor("#DDD0C8")
    charcoal = colors.HexColor("#222026")
    muted = colors.HexColor("#534F59")

    base_styles = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle(
            "FLTitle",
            parent=base_styles["Heading1"],
            fontName="Times-Bold",
            fontSize=20,
            leading=24,
            textColor=burgundy,
            spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "FLSubtitle",
            parent=base_styles["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            textColor=muted,
            spaceAfter=10,
        ),
        "h2": ParagraphStyle(
            "FLH2",
            parent=base_styles["Heading2"],
            fontName="Times-Bold",
            fontSize=13,
            leading=17,
            textColor=burgundy,
            spaceBefore=12,
            spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "FLBody",
            parent=base_styles["Normal"],
            fontName="Helvetica",
            fontSize=9.2,
            leading=13.5,
            textColor=charcoal,
            alignment=TA_LEFT,
        ),
        "small": ParagraphStyle(
            "FLSmall",
            parent=base_styles["Normal"],
            fontName="Helvetica",
            fontSize=8.2,
            leading=11.5,
            textColor=muted,
        ),
        "caption": ParagraphStyle(
            "FLCaption",
            parent=base_styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.3,
            leading=11,
            textColor=charcoal,
            alignment=TA_CENTER,
        ),
        "muted_center": ParagraphStyle(
            "FLMutedCenter",
            parent=base_styles["Normal"],
            fontName="Helvetica",
            fontSize=8.2,
            leading=11,
            textColor=muted,
            alignment=TA_CENTER,
        ),
        "table_hdr": ParagraphStyle(
            "FLTableHdr",
            parent=base_styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.2,
            leading=10.5,
            textColor=colors.white,
        ),
        "table_cell": ParagraphStyle(
            "FLTableCell",
            parent=base_styles["Normal"],
            fontName="Helvetica",
            fontSize=8.0,
            leading=10.5,
            textColor=charcoal,
        ),
    }

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=42,
        rightMargin=42,
        topMargin=42,
        bottomMargin=48,
        title="FibroLens AI Analysis Report",
        author="FibroLens AI Research System",
    )
    usable_width = A4[0] - 84

    story: list[Any] = []

    # 1. Header Banner
    story.append(Paragraph("FibroLens AI", styles["title"]))
    story.append(
        Paragraph(
            "Automated Uterine Ultrasound AI Analysis, Region Geometry &amp; Robustness Report",
            styles["subtitle"],
        )
    )

    meta_rows = [
        [
            Paragraph("<b>Report Generation Date</b>", styles["table_cell"]),
            Paragraph(escape(now.strftime("%Y-%m-%d %H:%M:%S UTC")), styles["table_cell"]),
            Paragraph("<b>Analysis Record ID</b>", styles["table_cell"]),
            Paragraph(escape(f"#{record.get('id', 'N/A')}"), styles["table_cell"]),
        ],
        [
            Paragraph("<b>Source Filename</b>", styles["table_cell"]),
            Paragraph(escape(str(record.get("filename", "Unknown"))), styles["table_cell"]),
            Paragraph("<b>Analysis Timestamp</b>", styles["table_cell"]),
            Paragraph(escape(str(record.get("created_at", "N/A"))), styles["table_cell"]),
        ],
        [
            Paragraph("<b>Classification Output</b>", styles["table_cell"]),
            Paragraph(
                f"<b>{escape(str(record.get('classification') or 'N/A'))}</b>",
                styles["table_cell"],
            ),
            Paragraph("<b>Raw Model Score</b>", styles["table_cell"]),
            Paragraph(escape(_format_score(record.get("model_score"))), styles["table_cell"]),
        ],
        [
            Paragraph("<b>Suitability Gate</b>", styles["table_cell"]),
            Paragraph(
                escape(
                    f"Passed (Score: {_format_score(record.get('suitability_score'))})"
                ),
                styles["table_cell"],
            ),
            Paragraph("<b>Grad-CAM Target Layer</b>", styles["table_cell"]),
            Paragraph(
                escape(str(record.get("gradcam_layer_name") or "Unavailable")),
                styles["table_cell"],
            ),
        ],
    ]
    meta_table = Table(
        meta_rows,
        colWidths=[
            usable_width * 0.22,
            usable_width * 0.28,
            usable_width * 0.22,
            usable_width * 0.28,
        ],
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), ivory_bg),
                ("BOX", (0, 0), (-1, -1), 0.75, border_col),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, border_col),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 8))

    # Model Information Section (if available)
    suit_ver = record.get("suitability_model_version") or "Ultrasound_Suitability_Checker.keras"
    hybrid_ver = record.get("hybrid_model_version") or "Hybrid_UNet_Swin_Final.keras"
    suit_shape = (
        str(health.get("suitability_input_shape"))
        if health and health.get("suitability_input_shape")
        else "128x128x3 (configured)"
    )
    hybrid_shape = (
        str(health.get("hybrid_input_shape"))
        if health and health.get("hybrid_input_shape")
        else "256x256x3 (configured)"
    )
    story.append(Paragraph("1. Model &amp; Inference Architecture", styles["h2"]))
    model_info_rows = [
        [
            Paragraph("<b>Component</b>", styles["table_hdr"]),
            Paragraph("<b>Artifact / Version</b>", styles["table_hdr"]),
            Paragraph("<b>Details</b>", styles["table_hdr"]),
        ],
        [
            Paragraph("Suitability Screening", styles["table_cell"]),
            Paragraph(escape(str(suit_ver)), styles["table_cell"]),
            Paragraph(f"Input shape: {escape(suit_shape)}", styles["table_cell"]),
        ],
        [
            Paragraph("Hybrid U-Net + Swin", styles["table_cell"]),
            Paragraph(escape(str(hybrid_ver)), styles["table_cell"]),
            Paragraph(
                f"Input shape: {escape(hybrid_shape)}; Binary classification head + U-Net Grad-CAM",
                styles["table_cell"],
            ),
        ],
    ]
    model_table = Table(
        model_info_rows,
        colWidths=[usable_width * 0.24, usable_width * 0.34, usable_width * 0.42],
        repeatRows=1,
    )
    model_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), burgundy),
                ("BACKGROUND", (0, 1), (-1, -1), colors.white),
                ("BOX", (0, 0), (-1, -1), 0.75, border_col),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, border_col),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(model_table)
    story.append(Spacer(1, 6))
    if record.get("explanation"):
        story.append(Paragraph(escape(str(record["explanation"])), styles["body"]))

    # 2. Primary Visual Outputs (Original, Overlay, Multi-Fibroid Instance, Grad-CAM Heatmap)
    region_analysis = record.get("region_analysis") or {}
    orig_src = (
        original_image_data_url
        if _decode_data_url_to_pil(original_image_data_url) is not None
        else record.get("image_thumbnail")
    )
    is_saliency_proxy = bool(region_analysis.get("is_saliency_proxy", True))
    overlay_label = (
        "Original Grad-CAM Overlay"
        if is_saliency_proxy
        else "Original Segmentation Overlay"
    )
    overlay_src = record.get("gradcam_overlay") or region_analysis.get("original_mask")
    instance_overlay_src = region_analysis.get("instance_overlay")
    gradcam_heatmap_src = (
        record.get("gradcam_heatmap") if record.get("gradcam_available") else None
    )

    cell_w = (usable_width - 14) / 2.0
    img_w = cell_w - 16
    img_h = 1.85 * inch

    visual_cells = [
        [
            [
                _build_rl_image(
                    orig_src,
                    max_width=img_w,
                    max_height=img_h,
                    fallback_text="Original ultrasound image unavailable",
                    styles=styles,
                ),
                Spacer(1, 4),
                Paragraph("Original Uploaded Ultrasound Image", styles["caption"]),
            ],
            [
                _build_rl_image(
                    overlay_src,
                    max_width=img_w,
                    max_height=img_h,
                    fallback_text="Overlay unavailable for this analysis",
                    styles=styles,
                ),
                Spacer(1, 4),
                Paragraph(escape(overlay_label), styles["caption"]),
            ],
        ],
        [
            [
                _build_rl_image(
                    instance_overlay_src,
                    max_width=img_w,
                    max_height=img_h,
                    fallback_text="Multi-fibroid instance overlay unavailable",
                    styles=styles,
                ),
                Spacer(1, 4),
                Paragraph("Multi-Fibroid Instance Visualization", styles["caption"]),
            ],
            [
                _build_rl_image(
                    gradcam_heatmap_src,
                    max_width=img_w,
                    max_height=img_h,
                    fallback_text="Grad-CAM heatmap unavailable for this analysis",
                    styles=styles,
                ),
                Spacer(1, 4),
                Paragraph("Grad-CAM Spatial Activation Heatmap", styles["caption"]),
            ],
        ],
    ]
    visual_table = Table(visual_cells, colWidths=[cell_w, cell_w])
    visual_table.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.75, border_col),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, border_col),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(
        KeepTogether(
            [
                Paragraph("2. Diagnostic &amp; Explainability Visualizations", styles["h2"]),
                visual_table,
            ]
        )
    )

    # 3. Multi-Fibroid Instance Analysis Table
    story.append(Paragraph("3. Multi-Fibroid Instance Analysis", styles["h2"]))
    if not region_analysis or not region_analysis.get("available"):
        story.append(
            Paragraph(
                escape(
                    region_analysis.get("error")
                    or "Connected-component instance analysis was not available for this record."
                ),
                styles["body"],
            )
        )
    else:
        total_regions = int(region_analysis.get("total_regions", 0))
        min_area_px = int(region_analysis.get("min_area_px", 0))
        threshold_val = region_analysis.get("activation_threshold", 0.5)
        filtered_out = int(region_analysis.get("filtered_out_count", 0))
        img_dims = f"{region_analysis.get('image_width', 0)}×{region_analysis.get('image_height', 0)} px"

        story.append(
            Paragraph(
                f"<b>Total Detected Connected Regions:</b> {total_regions} "
                f"(Activation threshold: {threshold_val}, Minimum area filter: {min_area_px} px², "
                f"Filtered noise components: {filtered_out}, Image space: {img_dims})",
                styles["body"],
            )
        )
        story.append(Spacer(1, 6))

        regions_list = region_analysis.get("regions") or []
        if not regions_list:
            story.append(
                Paragraph(
                    escape(
                        region_analysis.get("message")
                        or "0 connected foreground regions exceeded the threshold and minimum-area filter."
                    ),
                    styles["small"],
                )
            )
        else:
            reg_rows = [
                [
                    Paragraph("<b>Region ID</b>", styles["table_hdr"]),
                    Paragraph("<b>Pixel Area</b>", styles["table_hdr"]),
                    Paragraph("<b>Centroid (px)</b>", styles["table_hdr"]),
                    Paragraph("<b>Bounding Box (x, y, w, h)</b>", styles["table_hdr"]),
                    Paragraph("<b>Width × Height</b>", styles["table_hdr"]),
                ]
            ]
            for reg in regions_list:
                c = reg.get("centroid") or {}
                b = reg.get("bounding_box") or {}
                reg_rows.append(
                    [
                        Paragraph(escape(str(reg.get("id", "Region"))), styles["table_cell"]),
                        Paragraph(
                            f"{int(reg.get('pixel_area', 0)):,} px² ({reg.get('area_percentage', 0)}%)",
                            styles["table_cell"],
                        ),
                        Paragraph(
                            f"({float(c.get('x', 0.0)):.1f}, {float(c.get('y', 0.0)):.1f})",
                            styles["table_cell"],
                        ),
                        Paragraph(
                            f"({int(b.get('x', 0))}, {int(b.get('y', 0))}, {int(b.get('width', 0))}, {int(b.get('height', 0))})",
                            styles["table_cell"],
                        ),
                        Paragraph(
                            f"{int(reg.get('width', 0))} × {int(reg.get('height', 0))} px",
                            styles["table_cell"],
                        ),
                    ]
                )

            reg_table = Table(
                reg_rows,
                colWidths=[
                    usable_width * 0.16,
                    usable_width * 0.22,
                    usable_width * 0.18,
                    usable_width * 0.26,
                    usable_width * 0.18,
                ],
                repeatRows=1,
            )
            reg_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), burgundy),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ivory_bg]),
                        ("BOX", (0, 0), (-1, -1), 0.75, border_col),
                        ("INNERGRID", (0, 0), (-1, -1), 0.5, border_col),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                        ("LEFTPADDING", (0, 0), (-1, -1), 6),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            story.append(reg_table)

    # 4. Robustness Testing Results
    story.append(Paragraph("4. AI Segmentation Robustness Testing", styles["h2"]))
    if not robustness_result or not robustness_result.get("available"):
        story.append(
            Paragraph(
                "Robustness testing was not executed for this analysis session. No synthetic "
                "Dice or IoU scores were generated.",
                styles["body"],
            )
        )
    else:
        summary = robustness_result.get("summary") or {}
        baseline = robustness_result.get("baseline") or {}
        mean_dice = summary.get("mean_dice")
        mean_iou = summary.get("mean_iou")
        story.append(
            Paragraph(
                f"<b>Baseline Reference:</b> {escape(str(baseline.get('classification', 'N/A')))} "
                f"(Raw Score: {_format_score(baseline.get('model_score'))}) · "
                f"<b>Mean Dice:</b> {f'{mean_dice:.4f}' if mean_dice is not None else 'N/A'} · "
                f"<b>Mean IoU:</b> {f'{mean_iou:.4f}' if mean_iou is not None else 'N/A'} · "
                f"<b>Label Consistency:</b> {summary.get('label_consistency_count', 0)}/"
                f"{summary.get('total_variations', 5)}",
                styles["body"],
            )
        )
        story.append(Spacer(1, 6))

        rob_rows = [
            [
                Paragraph("<b>Image Variation</b>", styles["table_hdr"]),
                Paragraph("<b>Class / Score</b>", styles["table_hdr"]),
                Paragraph("<b>Dice Score</b>", styles["table_hdr"]),
                Paragraph("<b>IoU Score</b>", styles["table_hdr"]),
                Paragraph("<b>Stability Interpretation</b>", styles["table_hdr"]),
            ],
            [
                Paragraph("Original Baseline (Reference)", styles["table_cell"]),
                Paragraph(
                    f"{escape(str(baseline.get('classification', 'N/A')))} ({_format_score(baseline.get('model_score'))})",
                    styles["table_cell"],
                ),
                Paragraph("1.0000", styles["table_cell"]),
                Paragraph("1.0000", styles["table_cell"]),
                Paragraph("Reference Baseline", styles["table_cell"]),
            ],
        ]

        for var in robustness_result.get("variations") or []:
            d_val = var.get("dice_score")
            i_val = var.get("iou_score")
            cls_txt = (
                f"{var.get('classification')} ({_format_score(var.get('model_score'))})"
                if var.get("classification")
                else "Unavailable"
            )
            rob_rows.append(
                [
                    Paragraph(escape(str(var.get("label", var.get("key", "")))), styles["table_cell"]),
                    Paragraph(escape(cls_txt), styles["table_cell"]),
                    Paragraph(f"{d_val:.4f}" if d_val is not None else "N/A", styles["table_cell"]),
                    Paragraph(f"{i_val:.4f}" if i_val is not None else "N/A", styles["table_cell"]),
                    Paragraph(
                        escape(str(var.get("stability_interpretation", "N/A"))),
                        styles["table_cell"],
                    ),
                ]
            )

        rob_table = Table(
            rob_rows,
            colWidths=[
                usable_width * 0.28,
                usable_width * 0.22,
                usable_width * 0.12,
                usable_width * 0.12,
                usable_width * 0.26,
            ],
            repeatRows=1,
        )
        rob_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), burgundy),
                    ("BACKGROUND", (0, 1), (-1, 1), blush_bg),
                    ("ROWBACKGROUNDS", (0, 2), (-1, -1), [colors.white, ivory_bg]),
                    ("BOX", (0, 0), (-1, -1), 0.75, border_col),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, border_col),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(rob_table)

    # 5. Limitations & Required Disclaimer
    limitations_items = [
        "• Model Output Scope: Hybrid_UNet_Swin_Final.keras produces a binary classification score and TensorFlow GradientTape Grad-CAM spatial saliency map from the U-Net encoder branch rather than a pixel-wise anatomical segmentation decoder mask.",
        "• Connected Components vs. Biological Fibroids: OpenCV connected-component analysis identifies disconnected thresholded foreground regions (Fibroid 1, Fibroid 2, ...). Touching lesions remain merged and are not confirmed as separate biological fibroids.",
        "• Uncalibrated Pixel Geometry: All areas, centroids, bounding boxes, widths, and heights are measured strictly in image pixels and must not be interpreted as physical centimetres or millimetres.",
        "• Robustness Metrics Scope: Dice and IoU perturbation scores measure prediction consistency under controlled image perturbations; they do not establish diagnostic accuracy or clinical validation.",
    ]
    lim_paragraphs = [Paragraph(escape(line), styles["small"]) for line in limitations_items]

    disclaimer_box = Table(
        [[Paragraph(f"<b>Disclaimer:</b> {escape(REPORT_DISCLAIMER)}", styles["body"])]],
        colWidths=[usable_width],
    )
    disclaimer_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), blush_bg),
                ("BOX", (0, 0), (-1, -1), 0.9, burgundy),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )

    story.append(
        KeepTogether(
            [
                Paragraph("5. Technical Limitations &amp; Research Disclaimer", styles["h2"]),
                *lim_paragraphs,
                Spacer(1, 8),
                disclaimer_box,
            ]
        )
    )

    doc.build(story, canvasmaker=_make_numbered_canvas_cls())
    return buffer.getvalue(), report_filename
