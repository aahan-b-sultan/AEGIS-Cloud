"""Professional PDF report with classification, telemetry, and heatmap."""

from __future__ import annotations

import io
import json
from datetime import datetime

import numpy as np
from PIL import Image
from reportlab.lib.colors import Color, HexColor, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from app.models.scan import ScanLog
from app.services.radar_data import CLASSES

NAVY = HexColor("#0B1220")
PANEL = HexColor("#111C2E")
CYAN = HexColor("#06B6D4")
RED = HexColor("#EF4444")
AMBER = HexColor("#F59E0B")
GREEN = HexColor("#22C55E")
SLATE = HexColor("#64748B")
LIGHT = HexColor("#F1F5F9")
BORDER = HexColor("#CBD5E1")
VIOLET = HexColor("#C084FC")
CLASS_COLORS = {
    "drone": RED,
    "car": AMBER,
    "truck": SLATE,
    "cyclist": GREEN,
    "human": CYAN,
    "bird": VIOLET,
}


def _confidence_fraction(value: float) -> float:
    return value / 100.0 if value > 1.0 else value


def _colormap(value: float) -> tuple[int, int, int]:
    stops = [
        (0.0, (7, 12, 24)),
        (0.22, (16, 54, 110)),
        (0.45, (6, 182, 212)),
        (0.68, (250, 204, 21)),
        (0.86, (249, 115, 22)),
        (1.0, (239, 68, 68)),
    ]
    value = min(max(value, 0.0), 1.0)
    for i in range(len(stops) - 1):
        x0, c0 = stops[i]
        x1, c1 = stops[i + 1]
        if x0 <= value <= x1:
            t = (value - x0) / (x1 - x0)
            return tuple(int(c0[j] + (c1[j] - c0[j]) * t) for j in range(3))
    return stops[-1][1]


def _heatmap_image(heatmap: list[list[float]], width: int = 560, height: int = 220):
    array = np.asarray(heatmap, dtype=np.float32)
    if array.ndim != 2 or array.size == 0:
        return None
    vmin = float(np.percentile(array, 5.0))
    vmax = float(np.percentile(array, 99.5))
    if vmax <= vmin:
        vmax = vmin + 1.0
    normalized = np.clip((array - vmin) / (vmax - vmin), 0.0, 1.0)
    rgb = np.zeros((*normalized.shape, 3), dtype=np.uint8)
    for i in range(normalized.shape[0]):
        for j in range(normalized.shape[1]):
            rgb[i, j] = _colormap(float(normalized[i, j]))
    image = Image.fromarray(rgb, mode="RGB").resize(
        (width, height), Image.Resampling.BICUBIC
    )
    return ImageReader(image), vmin, vmax


def _draw_key_value(
    pdf: canvas.Canvas,
    x: float,
    y: float,
    label: str,
    value: str,
    *,
    label_width: float = 88.0,
    font_size: float = 8.5,
) -> None:
    pdf.setFillColor(SLATE)
    pdf.setFont("Helvetica-Bold", font_size)
    pdf.drawString(x, y, label.upper())
    pdf.setFillColor(NAVY)
    pdf.setFont("Helvetica", font_size)
    pdf.drawString(x + label_width, y, value[:74])


def _draw_section_title(pdf: canvas.Canvas, x: float, y: float, title: str) -> None:
    pdf.setFillColor(CYAN)
    pdf.rect(x, y + 3, 4, 11, fill=1, stroke=0)
    pdf.setFillColor(NAVY)
    pdf.setFont("Helvetica-Bold", 11)
    pdf.drawString(x + 10, y + 5, title.upper())


def _draw_probability_bars(
    pdf: canvas.Canvas,
    x: float,
    y: float,
    probabilities: dict[str, float],
    *,
    width: float = 240.0,
) -> float:
    for class_name in CLASSES:
        value = float(probabilities.get(class_name, 0.0))
        value = min(max(value, 0.0), 1.0)
        pdf.setFillColor(HexColor("#E2E8F0"))
        pdf.roundRect(x, y - 6, width, 7, 3.5, fill=1, stroke=0)
        pdf.setFillColor(CLASS_COLORS.get(class_name, CYAN))
        pdf.roundRect(x, y - 6, max(width * value, 1.0), 7, 3.5, fill=1, stroke=0)
        pdf.setFillColor(NAVY)
        pdf.setFont("Helvetica-Bold", 8)
        pdf.drawString(x, y + 4, class_name.upper())
        pdf.setFont("Helvetica", 8)
        pdf.drawRightString(x + width, y + 4, f"{value * 100:.1f}%")
        y -= 17
    return y


def _draw_heatmap(
    pdf: canvas.Canvas,
    x: float,
    y: float,
    heatmap: list[list[float]],
    *,
    width: float = 510.0,
    height: float = 180.0,
) -> float:
    rendered = _heatmap_image(heatmap, width=int(width), height=int(height))
    if rendered is None:
        return y
    image_reader, vmin, vmax = rendered
    pdf.drawImage(
        image_reader,
        x,
        y - height,
        width=width,
        height=height,
        preserveAspectRatio=False,
        mask=None,
    )
    pdf.setStrokeColor(BORDER)
    pdf.setLineWidth(0.6)
    pdf.rect(x, y - height, width, height, fill=0, stroke=1)
    pdf.setFillColor(SLATE)
    pdf.setFont("Helvetica", 7.5)
    pdf.drawString(x, y - height - 10, "DOPPLER BINS  \u2192  (approximate radial velocity)")
    pdf.saveState()
    pdf.translate(x - 10, y - height)
    pdf.rotate(90)
    pdf.drawString(0, 0, "RANGE BINS  \u2192")
    pdf.restoreState()

    # Compact color bar.
    bar_x = x + width + 12
    bar_y = y - height
    bar_w = 10
    steps = 80
    for i in range(steps):
        value = i / (steps - 1)
        color = _colormap(value)
        pdf.setFillColor(Color(color[0] / 255, color[1] / 255, color[2] / 255))
        pdf.rect(bar_x, bar_y + (height / steps) * i, bar_w, height / steps + 0.4, fill=1, stroke=0)
    pdf.setFillColor(SLATE)
    pdf.setFont("Helvetica", 7)
    pdf.drawString(bar_x + bar_w + 3, bar_y + height - 3, f"{vmax:.1f} dBm")
    pdf.drawString(bar_x + bar_w + 3, bar_y, f"{vmin:.1f} dBm")
    return y - height - 24


def generate_pdf_report(scan: ScanLog) -> bytes:
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    page_width, page_height = A4
    margin = 42
    content_width = page_width - 2 * margin

    effective_label = (
        scan.corrected_label
        if scan.user_verified and scan.corrected_label
        else scan.target_class
    )
    confidence = _confidence_fraction(float(scan.confidence or 0.0))
    probabilities: dict[str, float] = {}
    if scan.probabilities:
        try:
            probabilities = {
                str(k).lower(): float(v)
                for k, v in json.loads(scan.probabilities).items()
            }
        except (ValueError, TypeError):
            probabilities = {}
    telemetry: dict = {}
    if scan.telemetry_json:
        try:
            telemetry = json.loads(scan.telemetry_json)
        except (ValueError, TypeError):
            telemetry = {}
    heatmap = None
    if scan.heatmap_json:
        try:
            heatmap = json.loads(scan.heatmap_json)
        except (ValueError, TypeError):
            heatmap = None

    # Header
    pdf.setFillColor(NAVY)
    pdf.rect(0, page_height - 108, page_width, 108, fill=1, stroke=0)
    pdf.setFillColor(CYAN)
    pdf.rect(0, page_height - 112, page_width, 4, fill=1, stroke=0)
    pdf.setFillColor(white)
    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(margin, page_height - 50, "AEGIS")
    pdf.setFont("Helvetica", 10)
    pdf.setFillColor(HexColor("#94A3B8"))
    pdf.drawString(margin, page_height - 67, "RANGE-DOPPLER INTELLIGENCE / CLASSIFICATION REPORT")
    pdf.setFillColor(CYAN)
    pdf.setFont("Helvetica-Bold", 10)
    pdf.drawRightString(
        page_width - margin,
        page_height - 50,
        f"AEGIS-{int(scan.id):06d}",
    )
    pdf.setFillColor(HexColor("#94A3B8"))
    pdf.setFont("Helvetica", 8)
    pdf.drawRightString(
        page_width - margin,
        page_height - 66,
        (scan.timestamp or datetime.utcnow()).strftime("%Y-%m-%d %H:%M:%S UTC"),
    )

    y = page_height - 140
    _draw_section_title(pdf, margin, y, "Scan record")
    y -= 16
    _draw_key_value(pdf, margin, y, "Scan ID", str(scan.id))
    _draw_key_value(pdf, margin + 260, y, "Source", "Uploaded CSV" if scan.recording_id is None else "Recorded dataset")
    y -= 14
    _draw_key_value(pdf, margin, y, "Recording", str(scan.recording_id or "n/a"))
    _draw_key_value(pdf, margin + 260, y, "Frame", str(scan.frame_index if scan.frame_index is not None else "n/a"))
    y -= 14
    _draw_key_value(pdf, margin, y, "Model", str(scan.model_version or "n/a"))
    _draw_key_value(pdf, margin + 260, y, "Latency", f"{float(scan.latency_ms or 0.0):.1f} ms")

    y -= 26
    _draw_section_title(pdf, margin, y, "Classification")
    y -= 14

    # Classification banner
    banner_color = RED if scan.is_threat else (AMBER if scan.is_uncertain else CYAN)
    pdf.setFillColor(banner_color)
    pdf.roundRect(margin, y - 42, content_width, 42, 6, fill=1, stroke=0)
    pdf.setFillColor(white)
    pdf.setFont("Helvetica-Bold", 20)
    pdf.drawString(margin + 14, y - 27, effective_label.upper())
    pdf.setFont("Helvetica", 9)
    pdf.drawRightString(
        margin + content_width - 14,
        y - 20,
        f"CONFIDENCE {confidence * 100:.1f}%",
    )
    status = "THREAT" if scan.is_threat else ("UNCERTAIN" if scan.is_uncertain else "NON-THREAT")
    pdf.drawRightString(margin + content_width - 14, y - 33, status)
    y -= 60

    if probabilities:
        _draw_probability_bars(pdf, margin, y, probabilities, width=content_width * 0.55)
    else:
        pdf.setFillColor(SLATE)
        pdf.setFont("Helvetica", 8)
        pdf.drawString(margin, y, "Class probabilities were not stored for this scan.")
        y -= 20

    # Verification / evaluation block on the right.
    block_x = margin + content_width * 0.62
    block_y = y + 38
    pdf.setFillColor(LIGHT)
    pdf.roundRect(block_x, block_y - 64, content_width * 0.38, 64, 5, fill=1, stroke=0)
    pdf.setFillColor(NAVY)
    pdf.setFont("Helvetica-Bold", 8)
    pdf.drawString(block_x + 10, block_y - 14, "OPERATOR VERIFICATION")
    pdf.setFont("Helvetica", 8)
    pdf.setFillColor(SLATE)
    verified = "Yes" if scan.user_verified else "No"
    pdf.drawString(block_x + 10, block_y - 28, f"Verified: {verified}")
    if scan.corrected_label:
        pdf.drawString(block_x + 10, block_y - 40, f"Corrected: {scan.corrected_label.upper()}")
    if scan.true_label:
        correct = "correct" if scan.is_correct else "incorrect"
        pdf.drawString(block_x + 10, block_y - 52, f"Ground truth: {scan.true_label.upper()} ({correct})")

    y -= 70
    _draw_section_title(pdf, margin, y, "Physical telemetry (approximate)")
    y -= 16
    telemetry_rows = [
        ("Range", f"{float(telemetry.get('range_m', 0.0)):.2f} m"),
        ("Radial velocity", f"{float(telemetry.get('radial_velocity_kmh', 0.0)):+.2f} km/h"),
        ("Peak power", f"{float(telemetry.get('peak_power_dbm', 0.0)):.1f} dBm"),
        ("Noise floor", f"{float(telemetry.get('noise_floor_dbm', 0.0)):.1f} dBm"),
        ("SNR proxy", f"{float(telemetry.get('snr_proxy_db', 0.0)):.1f} dB"),
        ("Doppler spread", f"{float(telemetry.get('doppler_spread_kmh', 0.0)):.2f} km/h"),
        ("Range extent", f"{float(telemetry.get('range_extent_m', 0.0)):.2f} m"),
        ("Total power", f"{float(telemetry.get('total_power_dbm', 0.0)):.1f} dBm"),
    ]
    for index, (label, value) in enumerate(telemetry_rows):
        column = index % 2
        row = index // 2
        _draw_key_value(
            pdf,
            margin + column * (content_width / 2),
            y - row * 13,
            label,
            value,
            label_width=86,
            font_size=8,
        )

    y -= 62
    if heatmap:
        _draw_section_title(pdf, margin, y, "Range-Doppler signature")
        y -= 12
        y = _draw_heatmap(pdf, margin + 6, y, heatmap, width=content_width - 44, height=170)
    else:
        pdf.setFillColor(SLATE)
        pdf.setFont("Helvetica", 8)
        pdf.drawString(margin, y, "Heatmap not stored for this scan.")

    # Footer
    pdf.setStrokeColor(BORDER)
    pdf.setLineWidth(0.6)
    pdf.line(margin, 58, page_width - margin, 58)
    pdf.setFillColor(SLATE)
    pdf.setFont("Helvetica", 7)
    pdf.drawString(
        margin,
        44,
        "AEGIS is a simulation and decision-support prototype. Outputs are not certified for operational targeting.",
    )
    pdf.drawRightString(page_width - margin, 44, "Page 1 / 1")

    pdf.showPage()
    pdf.save()
    return buffer.getvalue()
