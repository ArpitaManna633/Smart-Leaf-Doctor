"""Streamlit front end for Smart Leaf Doctor.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.advice import split_label
from src.database import add_scan, delete_scan, list_plant_scans, list_scans, plant_names, session
from src.predictor import diagnose
from src.report import build_report

MODEL_PATH = ROOT / "models" / "leaf_doctor.pt"
CLASSICAL_PATH = ROOT / "models" / "classical.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
DB_PATH = ROOT / "data" / "history.db"
UPLOADS = ROOT / "data" / "uploads"
EXAMPLES = ROOT / "examples"

st.set_page_config(page_title="Smart Leaf Doctor", page_icon="🌿", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem; max-width: 1150px;}
    div[data-testid="stMetric"] {
        background: #f3f7f3; border: 1px solid #d5e3d6;
        padding: 0.6rem 0.8rem; border-radius: 8px;
    }
    div[data-testid="stMetric"] * {color: #1f3d27 !important;}
    </style>
    """,
    unsafe_allow_html=True,
)

RISK_ICON = {"Low": "🟢", "Medium": "🟠", "High": "🔴", "Unknown": "⚪"}


# ---------------------------------------------------------------- helpers
def _decode(file) -> np.ndarray:
    data = np.frombuffer(file.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"{getattr(file, 'name', 'That file')} is not a readable JPG or PNG.")
    return image


def _downscale(image: np.ndarray, max_side: int = 1000) -> np.ndarray:
    height, width = image.shape[:2]
    scale = max_side / max(height, width)
    if scale < 1:
        return cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    return image


def _rgb(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def _gray_rgb(mask: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)


def _save_image(image_bgr: np.ndarray) -> Path:
    UPLOADS.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp.now().strftime("%Y%m%d%H%M%S%f")
    path = UPLOADS / f"{stamp}.jpg"
    cv2.imwrite(str(path), _downscale(image_bgr), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return path


def _record(image_bgr: np.ndarray, result, plant: str) -> Path:
    path = _save_image(image_bgr)
    with session(DB_PATH) as conn:
        add_scan(
            conn,
            image_path=str(path),
            crop=result.crop,
            disease=result.disease,
            label=result.label or "",
            confidence=result.confidence,
            infected_area_pct=result.segment.infected_area_pct,
            classical_label=result.segment.classical_label,
            summary=result.advice.summary,
            risk=result.risk,
            lesion_count=result.segment.lesion_count,
            plant_name=plant or None,
        )
    return path


def _diagnose(image: np.ndarray, crop_filter: str, heatmap: bool = True):
    return diagnose(
        image,
        model_path=MODEL_PATH,
        classical_path=CLASSICAL_PATH,
        crop_filter=crop_filter,
        with_heatmap=heatmap,
    )


def _metrics() -> dict | None:
    if METRICS_PATH.exists():
        try:
            return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
    return None


def _crop_options() -> list[str]:
    """Crops the trained model knows, so imported datasets (PlantDoc etc.) appear automatically."""
    metrics = _metrics()
    crops = sorted({c.split("___")[0] for c in (metrics or {}).get("classes", [])})
    return ["Auto", *(crops or ["Tomato", "Potato", "Maize", "Rice"])]


def _synthetic_warning() -> None:
    metrics = _metrics()
    if metrics and metrics.get("dataset", {}).get("synthetic"):
        st.warning(
            "The models in this folder were trained on SYNTHETIC demo drawings, not real leaves. "
            "Run `python scripts/prepare_data.py` and `python scripts/train.py` for real results."
        )


# ---------------------------------------------------------------- scan page
def _show_result(result, image: np.ndarray, saved: Path, plant: str) -> None:
    seg = result.segment
    st.subheader(f"{result.crop}: {result.disease}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Confidence", "—" if result.confidence is None else f"{result.confidence * 100:.1f}%")
    c2.metric("Discolored area", f"{seg.infected_area_pct:.1f}%")
    c3.metric("Lesions counted", seg.lesion_count)
    c4.metric("Risk level", f"{RISK_ICON.get(result.risk, '')} {result.risk}")
    if result.risk_text:
        st.info(result.risk_text)
    if result.note:
        st.warning(result.note)

    tab_seg, tab_ai, tab_advice, tab_more = st.tabs(
        ["Image processing steps", "Why this diagnosis (AI focus)", "Advice", "Details"]
    )

    with tab_seg:
        st.caption(
            "Each step of the OpenCV pipeline: resize and blur, find green tissue (Excess-Green + Otsu), "
            "cut out the leaf, then mark every pixel inside the leaf that is not healthy green."
        )
        row1 = st.columns(3)
        row1[0].image(_rgb(_downscale(seg.resized_bgr, 480)), caption="1. Resized photo")
        row1[1].image(_rgb(_downscale(seg.denoised_bgr, 480)), caption="2. Gaussian blur (noise removed)")
        row1[2].image(_gray_rgb(_downscale(seg.green_mask, 480)), caption="3. Excess-Green + Otsu mask")
        row2 = st.columns(3)
        row2[0].image(_rgb(_downscale(seg.leaf_cutout_bgr, 480)), caption="4. Leaf cut out")
        row2[1].image(_gray_rgb(_downscale(seg.infected_mask, 480)), caption="5. Damaged tissue mask")
        row2[2].image(
            _rgb(_downscale(seg.overlay_bgr, 480)),
            caption="6. Result: green outline = leaf, red = damaged",
        )
        st.write(seg.classical_detail)
        d1, d2, d3 = st.columns(3)
        d1.metric("Yellow tissue", f"{seg.yellow_pct:.1f}%")
        d2.metric("Brown/dark tissue", f"{seg.brown_pct:.1f}%")
        d3.metric("Severity grade", f"{seg.severity_grade} of 3 ({seg.classical_label})")

    with tab_ai:
        if result.heatmap_bgr is not None:
            a, b = st.columns(2)
            a.image(_rgb(_downscale(seg.resized_bgr, 480)), caption="Original")
            b.image(
                _rgb(_downscale(result.heatmap_bgr, 480)),
                caption="Grad-CAM: red/yellow = where the CNN looked",
            )
            st.caption("If the hot area is on the leaf spots, the model is using the right evidence.")
        else:
            st.info("Grad-CAM needs the trained CNN. Train it with `python scripts/train.py`.")
        if result.models_used:
            st.write("**Methods used:** " + "; ".join(result.models_used))
        if result.cnn_top:
            crop, disease = split_label(result.cnn_top[0])
            st.write(f"CNN says: **{crop} — {disease}** ({result.cnn_top[1] * 100:.0f}%)")
        if result.classical_top:
            crop, disease = split_label(result.classical_top[0])
            st.write(f"Feature classifier says: **{crop} — {disease}** ({result.classical_top[1] * 100:.0f}%)")
        if result.agree is True:
            st.success("Both methods agree.")
        elif result.agree is False:
            st.error("The methods disagree. Treat the result with care and retake the photo.")

    with tab_advice:
        st.write(result.advice.summary)
        left, right = st.columns(2)
        with left:
            st.markdown("**What to do now**")
            for step in result.advice.treatment:
                st.write(f"- {step}")
        with right:
            st.markdown("**How to reduce a repeat**")
            for step in result.advice.prevention:
                st.write(f"- {step}")

    with tab_more:
        if result.top3:
            st.markdown("**Other likely diagnoses**")
            table = pd.DataFrame(
                [
                    {"Crop": split_label(label)[0], "Disease": split_label(label)[1],
                     "Probability": f"{prob * 100:.1f}%"}
                    for label, prob in result.top3
                ]
            )
            st.dataframe(table, hide_index=True)
        if seg.lesions:
            st.markdown("**Largest lesions found**")
            st.dataframe(
                pd.DataFrame(seg.lesions[:8]).rename(
                    columns={"area_pct": "Area (% of leaf)", "circularity": "Roundness (1 = circle)",
                             "cx": "x", "cy": "y"}
                ).round(2),
                hide_index=True,
            )
        st.caption("Round, evenly sized spots often fit leaf spot or blight. Long streaks fit blight or bacterial disease.")

    pdf = build_report(
        crop=result.crop,
        disease=result.disease,
        confidence=result.confidence,
        infected_area_pct=seg.infected_area_pct,
        classical_label=seg.classical_label,
        advice=result.advice,
        image_path=saved,
        overlay_bgr=seg.overlay_bgr,
        heatmap_bgr=result.heatmap_bgr,
        risk=result.risk,
        risk_text=result.risk_text,
        lesion_count=seg.lesion_count,
        models_used=result.models_used,
        plant_name=plant or None,
    )
    st.download_button(
        "Download PDF report", data=pdf, file_name="smart-leaf-doctor-report.pdf", mime="application/pdf"
    )
    st.caption("This scan was saved to History.")
    st.caption("Educational estimate from a leaf photo. Confirm spraying with a local agriculture office.")


def _page_scan() -> None:
    st.title("🌿 Smart Leaf Doctor")
    st.write(
        "Upload a leaf photo or use the camera. The app separates the leaf from the background, measures how much "
        "is discolored, names the most likely crop and disease, and gives treatment steps."
    )
    _synthetic_warning()

    left, right = st.columns(2)
    with left:
        upload = st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png"])
    with right:
        camera = st.camera_input("Or take a photo")

    examples = {
        p.stem.replace("___", " — ").replace("_", " "): p
        for p in (sorted(EXAMPLES.glob("*.jpg")) if EXAMPLES.exists() else [])
    }
    example_choice = None
    if examples:
        example_choice = st.selectbox("Or try a sample leaf", ["None", *examples])

    o1, o2 = st.columns(2)
    crop_filter = o1.selectbox(
        "Crop",
        _crop_options(),
        help="Auto reads the crop from the photo. Pick a crop if you already know what you planted.",
    )
    plant = o2.text_input(
        "Plant or plot name (optional)",
        placeholder="e.g. Tomato row 3",
        help="Scans with the same name are tracked together in History so you can see if the plant improves.",
    ).strip()

    image = None
    try:
        if upload is not None:
            image = _decode(upload)
        elif camera is not None:
            image = _decode(camera)
        elif example_choice and example_choice != "None":
            image = cv2.imread(str(examples[example_choice]))
    except ValueError as error:
        st.error(str(error))
        return

    if image is None:
        st.session_state.pop("scan", None)
        st.info("Add a photo to start. One leaf, daylight, and a plain background give the best reading.")
        return

    key = hashlib.md5(image.tobytes() + crop_filter.encode()).hexdigest()
    st.image(_rgb(_downscale(image, 640)), caption="Selected photo", width=420)
    if st.button("Analyze leaf", type="primary"):
        with st.spinner("Processing the leaf..."):
            result = _diagnose(image, crop_filter)
            saved = _record(image, result, plant)
        st.session_state["scan"] = {"key": key, "result": result, "saved": saved, "plant": plant}

    scan = st.session_state.get("scan")
    if scan and scan["key"] == key:
        _show_result(scan["result"], image, scan["saved"], scan["plant"])


# ---------------------------------------------------------------- batch page
def _page_batch() -> None:
    st.title("Field scouting (many leaves)")
    st.write("Upload several leaf photos at once. You get one table you can sort and download as CSV.")
    _synthetic_warning()
    files = st.file_uploader("Leaf photos", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    crop_filter = st.selectbox("Crop", _crop_options(), key="batch_crop")
    if not files:
        st.info("Select two or more photos to compare.")
        return
    if not st.button("Analyze all", type="primary"):
        return
    rows = []
    progress = st.progress(0.0)
    for number, file in enumerate(files, 1):
        try:
            image = _decode(file)
            result = _diagnose(image, crop_filter, heatmap=False)
            rows.append(
                {
                    "File": file.name,
                    "Crop": result.crop,
                    "Diagnosis": result.disease,
                    "Confidence %": None if result.confidence is None else round(result.confidence * 100, 1),
                    "Discolored %": result.segment.infected_area_pct,
                    "Lesions": result.segment.lesion_count,
                    "Risk": result.risk,
                }
            )
        except ValueError as error:
            rows.append({"File": file.name, "Diagnosis": f"Error: {error}"})
        progress.progress(number / len(files))
    table = pd.DataFrame(rows)
    st.dataframe(table, hide_index=True)
    if "Risk" in table:
        c1, c2, c3 = st.columns(3)
        c1.metric("Leaves scanned", len(table))
        c2.metric("High risk", int((table["Risk"] == "High").sum()))
        c3.metric("Looks healthy", int((table["Diagnosis"] == "Healthy").sum()))
    st.download_button("Download CSV", table.to_csv(index=False).encode("utf-8"), "leaf-scan-results.csv", "text/csv")


# ---------------------------------------------------------------- history page
def _page_history() -> None:
    st.title("History")
    st.write("Earlier scans stay on this computer so you can see whether a crop is improving.")
    with session(DB_PATH) as conn:
        rows = list_scans(conn)
        plants = plant_names(conn)
        if not rows:
            st.info("No scans yet. Analyze a leaf and it will show up here.")
            return

        if plants:
            st.subheader("Track one plant over time")
            chosen = st.selectbox("Plant or plot", plants)
            series = pd.DataFrame([dict(r) for r in list_plant_scans(conn, chosen)])
            if len(series) >= 2:
                chart = series.set_index("created_at")[["infected_area_pct"]].rename(
                    columns={"infected_area_pct": "Discolored area %"}
                )
                st.line_chart(chart)
                change = series["infected_area_pct"].iloc[-1] - series["infected_area_pct"].iloc[0]
                if change > 3:
                    st.error(f"Damage went UP by {change:.1f} points since the first scan. Act soon.")
                elif change < -3:
                    st.success(f"Damage went DOWN by {abs(change):.1f} points. The treatment may be working.")
                else:
                    st.info("Damage is about the same as the first scan.")
            else:
                st.caption("Scan this plant again later to see a trend.")

    frame = pd.DataFrame([dict(row) for row in rows])
    columns = ["created_at", "plant_name", "crop", "disease", "confidence", "infected_area_pct", "risk"]
    show = frame[[c for c in columns if c in frame]].rename(
        columns={
            "created_at": "When", "plant_name": "Plant", "crop": "Crop", "disease": "Disease",
            "confidence": "Confidence", "infected_area_pct": "Discolored %", "risk": "Risk",
        }
    )
    st.subheader("All scans")
    st.dataframe(show, hide_index=True)

    labels = [f"{row['id']} — {row['created_at']} — {row['crop']} {row['disease']}" for row in rows]
    choice = st.selectbox("Open a saved scan", labels)
    selected = rows[labels.index(choice)]
    image_path = selected["image_path"]
    if image_path and Path(image_path).exists():
        st.image(image_path, width=360)
    st.write(selected["summary"] or "")
    if st.button("Delete this scan"):
        with session(DB_PATH) as conn:
            delete_scan(conn, int(selected["id"]))
        if image_path and Path(image_path).exists():
            Path(image_path).unlink()
        st.rerun()


# ---------------------------------------------------------------- dashboard
def _page_dashboard() -> None:
    st.title("Dashboard")
    with session(DB_PATH) as conn:
        rows = list_scans(conn, limit=500)
    if not rows:
        st.info("The dashboard fills in after the first scans.")
        return
    frame = pd.DataFrame([dict(row) for row in rows])
    healthy = int(frame["disease"].eq("Healthy").sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Scans", len(frame))
    c2.metric("Read as healthy", f"{healthy} of {len(frame)}")
    c3.metric("Average discolored area", f"{frame['infected_area_pct'].mean():.1f}%")
    high = int(frame["risk"].eq("High").sum()) if "risk" in frame else 0
    c4.metric("High-risk scans", high)

    st.subheader("Most common diagnoses")
    st.bar_chart(frame.assign(name=frame["crop"] + " — " + frame["disease"])["name"].value_counts())
    st.subheader("Scans by crop")
    st.bar_chart(frame["crop"].value_counts())
    if "risk" in frame and frame["risk"].notna().any():
        st.subheader("Scans by risk level")
        st.bar_chart(frame["risk"].value_counts())


# ---------------------------------------------------------------- method page
def _page_method() -> None:
    st.title("How it works")
    st.write(
        "Smart Leaf Doctor turns a leaf photo into a diagnosis in four stages: image preprocessing and colour "
        "segmentation, feature extraction, classification by two independent methods, and farmer-ready advice."
    )
    st.subheader("Pipeline")
    st.markdown(
        """
1. **Preprocessing and colour segmentation (OpenCV).** Resize, Gaussian blur, Excess-Green index with Otsu threshold to find the leaf, then HSV colour rules mark yellow, brown and pale tissue. This gives the discolored-area percentage, a severity grade, and a count and shape of every lesion.
2. **Feature extraction.** Each leaf becomes a vector of 68 numbers: HSV and Lab colour statistics, lesion colour, GLCM and Local Binary Pattern texture, and leaf shape.
3. **Classification, two methods.**
   - *Feature classifier:* RandomForest or SVM trained on those features (classical machine learning).
   - *MobileNetV2:* a CNN pre-trained on ImageNet and fine-tuned on leaf photos (transfer learning).
   The two probability lists are combined (60% CNN, 40% features). If they disagree, the app says so.
4. **Explainability and advice.** Grad-CAM shows where the CNN looked. A risk level (low, medium, high) combines the disease type with the damaged area, and crop-specific treatment and prevention steps are shown. Every scan is stored so a plant can be tracked over time.
        """
    )

    metrics = _metrics()
    if not metrics:
        st.info("Train the models to see held-out accuracy here. The commands are in the README.")
    else:
        if metrics.get("dataset", {}).get("synthetic"):
            _synthetic_warning()
        st.subheader("Accuracy on held-out photos")
        results = metrics.get("results", {})
        names = {"features": f"{metrics.get('classical_model', 'Feature')} (features)", "cnn": "MobileNetV2 CNN",
                 "combined": "Combined"}
        cols = st.columns(max(len(results), 1))
        for col, (key, value) in zip(cols, results.items()):
            col.metric(names.get(key, key), f"{value['accuracy'] * 100:.1f}%")
        binary = metrics.get("binary", {})
        if binary:
            st.markdown("**Healthy vs diseased** (crops with a healthy class)")
            bcols = st.columns(len([k for k in binary if k.endswith("accuracy")]) or 1)
            labels = {"features_binary_accuracy": "Features", "cnn_binary_accuracy": "CNN",
                      "combined_binary_accuracy": "Combined", "color_method_binary_accuracy": "Color method only"}
            for col, key in zip(bcols, [k for k in binary if k.endswith("accuracy")]):
                col.metric(labels.get(key, key), f"{binary[key] * 100:.1f}%")
        left, right = st.columns(2)
        if (ROOT / "models" / "confusion_matrix.png").exists():
            left.image(str(ROOT / "models" / "confusion_matrix.png"), caption="Confusion matrix")
        if (ROOT / "models" / "comparison.png").exists():
            right.image(str(ROOT / "models" / "comparison.png"), caption="Method comparison")
        if metrics.get("top_features"):
            st.markdown("**Features the classifier relies on most**")
            st.bar_chart(pd.DataFrame(metrics["top_features"], columns=["feature", "importance"]).set_index("feature"))
        st.caption(
            f"Trained on {metrics.get('train_images', '?')} photos, tested on {metrics.get('val_images', '?')} "
            f"unseen photos. {metrics.get('notes', '')}"
        )

    st.subheader("Datasets")
    st.markdown(
        """
- Tomato, potato and maize photos come from the PlantVillage collection (Hughes and Salathé, 2015), using the PlantVillage10 mirror.
- Rice photos are the Sethy rice leaf set (bacterial blight, blast, brown spot and tungro), which has no healthy class.
- You can add PlantDoc or your own field photos by placing them in `data/train/<Crop___Disease>/` and `data/val/<Crop___Disease>/`.
- Lab photos with a plain background are easier than field photos. A low confidence score means the picture should be retaken or checked by a person.
        """
    )


pages = {
    "Scan a leaf": _page_scan,
    "Field scouting (batch)": _page_batch,
    "History": _page_history,
    "Dashboard": _page_dashboard,
    "How it works": _page_method,
}
choice = st.sidebar.radio("Menu", list(pages))
st.sidebar.caption("Smart Leaf Doctor\nPlant disease detection with leaf image processing")
pages[choice]()
