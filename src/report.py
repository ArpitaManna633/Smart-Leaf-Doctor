"""PDF crop-health report with the photo, the damage overlay and the advice."""

from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from fpdf import FPDF

from src.advice import Advice


def _safe(text: str) -> str:
    """The built-in PDF fonts only support latin-1."""
    return (
        str(text)
        .replace("—", "-")
        .replace("–", "-")
        .replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
        .encode("latin-1", "replace")
        .decode("latin-1")
    )


def _write_temp(image_bgr: np.ndarray, folder: str, name: str) -> str:
    path = str(Path(folder) / name)
    cv2.imwrite(path, image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return path


def build_report(
    *,
    crop: str,
    disease: str,
    confidence: float | None,
    infected_area_pct: float,
    classical_label: str,
    advice: Advice,
    image_path: Path | None,
    overlay_bgr: np.ndarray | None = None,
    heatmap_bgr: np.ndarray | None = None,
    risk: str | None = None,
    risk_text: str | None = None,
    lesion_count: int | None = None,
    models_used: list[str] | None = None,
    plant_name: str | None = None,
) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, "Smart Leaf Doctor", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 6, "Crop-health report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    stamp = f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    if plant_name:
        stamp += f"   Plant: {plant_name}"
    pdf.cell(0, 6, _safe(stamp), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    with tempfile.TemporaryDirectory() as folder:
        images: list[tuple[str, str]] = []
        if image_path is not None and Path(image_path).exists():
            images.append((str(image_path), "Photo"))
        if overlay_bgr is not None:
            images.append((_write_temp(overlay_bgr, folder, "overlay.jpg"), "Damage (red)"))
        if heatmap_bgr is not None:
            images.append((_write_temp(heatmap_bgr, folder, "heat.jpg"), "CNN focus"))
        if images:
            width = min(60, 180 / len(images))
            top = pdf.get_y()
            for index, (path, caption) in enumerate(images):
                x = 10 + index * (width + 4)
                pdf.image(path, x=x, y=top, w=width, h=width)
                pdf.set_xy(x, top + width + 1)
                pdf.set_font("Helvetica", "I", 8)
                pdf.cell(width, 4, caption)
            pdf.set_y(top + width + 8)

    confidence_text = "n/a" if confidence is None else f"{confidence * 100:.1f}%"
    rows = [
        ("Crop", crop),
        ("Diagnosis", disease),
        ("Confidence", confidence_text),
        ("Estimated discolored area", f"{infected_area_pct:.1f}% of the leaf"),
        ("Color-segmentation reading", classical_label),
    ]
    if lesion_count is not None:
        rows.append(("Lesions counted", str(lesion_count)))
    if risk:
        rows.append(("Risk level", risk))
    for label, value in rows:
        pdf.set_font("Helvetica", "B", 11)
        pdf.multi_cell(0, 6, _safe(f"{label}: {value}"), new_x="LMARGIN", new_y="NEXT")
    if risk_text:
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 5, _safe(risk_text), new_x="LMARGIN", new_y="NEXT")
    if models_used:
        pdf.set_font("Helvetica", "", 9)
        pdf.multi_cell(0, 5, _safe("Methods: " + "; ".join(models_used)), new_x="LMARGIN", new_y="NEXT")

    def section(title: str, lines) -> None:
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 12)
        pdf.multi_cell(0, 7, _safe(title), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
        for line in lines:
            pdf.multi_cell(0, 6, _safe(line), new_x="LMARGIN", new_y="NEXT")

    section("What this means", [advice.summary])
    section("What to do now", [f"- {step}" for step in advice.treatment])
    section("How to reduce the chance of a repeat", [f"- {step}" for step in advice.prevention])

    pdf.ln(3)
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(
        0,
        5,
        "Educational estimate from a leaf photo. Confirm important decisions with a local agriculture office "
        "before spraying. Product choice and dose depend on your region.",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    return bytes(pdf.output())
