#!/usr/bin/env python3
"""Compare three trained SOHAS classifiers with one uploaded image."""

from __future__ import annotations

from hashlib import sha256
from html import escape
from pathlib import Path

import cv2
import joblib
import streamlit as st

from inference import CLASS_NAMES, Prediction, compare_image, decode_image, deployed_models

ROOT = Path(__file__).resolve().parent
MODELS = deployed_models(ROOT)

st.set_page_config(page_title="SOHAS · Nhận diện vật thể", layout="wide")

STYLE = """
<style>
    .stMainBlockContainer, .block-container {
        max-width: 1280px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    h1 { font-size: clamp(1.8rem, 3vw, 2.5rem); letter-spacing: -0.025em; }
    h3 { font-size: 1.15rem; }
    [data-testid="stImage"] img { max-height: 280px; object-fit: contain; }
    .result-table { width: 100%; table-layout: fixed; border-collapse: collapse; }
    .result-table th, .result-table td {
        padding: 1rem .75rem; text-align: left; overflow-wrap: anywhere;
        border: none; border-bottom: 1px solid #e1e7f0;
    }
    .result-table th { color: #58677b; font-size: .85rem; font-weight: 500; }
    .result-table td { font-size: 1rem; vertical-align: middle; }
    .result-table td:last-child { font-variant-numeric: tabular-nums; }
    .weapon-label { color: #a33025; font-weight: 600; }
    .result-table small { display: block; color: #58677b; font-size: .75rem; }
    @media (max-width: 640px) {
        .result-table th, .result-table td { padding: .8rem .4rem; }
        .result-table td { font-size: .9rem; }
    }
    [data-testid="stCaptionContainer"] { overflow-wrap: anywhere; }
    ::selection { background: #dce9ff; color: #18243a; }
    :focus-visible { outline: 2px solid #235ad1; outline-offset: 3px; }
    @media (max-width: 640px) {
        .stMainBlockContainer, .block-container { padding: 1.5rem 1rem; }
    }
</style>
"""


@st.cache_resource(show_spinner=False)
def load_model(path: str, modified_ns: int):
    """Reload a model when its file is replaced."""
    return joblib.load(path)


def cached_model(path: Path):
    return load_model(str(path), path.stat().st_mtime_ns)


def show_results(results: dict[str, Prediction | str]) -> None:
    rows = []
    for name, spec in MODELS.items():
        result = results.get(name)
        if isinstance(result, Prediction):
            label = escape(CLASS_NAMES[result.class_name])
            style = ' class="weapon-label"' if result.class_name in {"knife", "pistol"} else ""
            score = f"{result.score:.1%}" if result.is_probability else f"{result.score:.2f}"
            unit = "Xác suất" if result.is_probability else "Điểm SVM"
            rows.append(
                f"<tr><td>{escape(name)}</td><td{style}>{label}</td>"
                f"<td>{score}<small>{unit}</small></td></tr>"
            )
        else:
            status = "Thiếu model" if not spec.path.is_file() else (
                "Lỗi dự đoán" if isinstance(result, str) else "Chưa phân loại"
            )
            rows.append(f"<tr><td>{escape(name)}</td><td colspan='2'>{status}</td></tr>")
    st.markdown(
        '<table class="result-table"><thead><tr><th>Mô hình</th>'
        '<th>Dự đoán</th><th>Điểm</th></tr></thead><tbody>'
        + "".join(rows) + "</tbody></table>",
        unsafe_allow_html=True,
    )
    for name, result in results.items():
        if isinstance(result, str):
            with st.expander(f"{name}: chi tiết"):
                st.write(result)


def show_score_charts(results: dict[str, Prediction | str]) -> None:
    available = {name: result for name, result in results.items() if isinstance(result, Prediction)}
    if not available:
        return
    st.subheader("Điểm theo lớp")
    for tab, (name, result) in zip(st.tabs(list(available)), available.items()):
        with tab:
            unit = "Xác suất (%)" if result.is_probability else "Điểm quyết định SVM"
            multiplier = 100 if result.is_probability else 1
            values = [
                {
                    "class": CLASS_NAMES[label],
                    "score": score * multiplier,
                    "predicted": label == result.class_name,
                }
                for label, score in result.distribution
            ]
            low = min(0, min(row["score"] for row in values))
            high = max(0, max(row["score"] for row in values))
            span = high - low or 1
            spec = {
                "height": 250,
                "data": {"values": values},
                "encoding": {
                    "y": {"field": "class", "type": "nominal", "sort": "-x",
                          "title": None, "axis": {"labelLimit": 160, "labelFontSize": 13}},
                    "x": {"field": "score", "type": "quantitative", "title": unit,
                          "scale": {"domain": [low - span * .03, high + span * .18]}},
                },
                "layer": [
                    {"mark": {"type": "bar", "cornerRadiusEnd": 3, "height": 22},
                     "encoding": {
                         "color": {"condition": {"test": "datum.predicted", "value": "#235ad1"},
                                   "value": "#a4bce8"},
                         "tooltip": [{"field": "class", "title": "Vật thể"},
                                     {"field": "score", "title": unit, "format": ".2f"}],
                     }},
                    {"mark": {"type": "text", "align": "left", "dx": 7, "color": "#18243a"},
                     "encoding": {"text": {"field": "score", "type": "quantitative", "format": ".2f"}}},
                ],
                "config": {"view": {"stroke": None}, "axis": {"labelColor": "#58677b",
                           "titleColor": "#58677b", "gridColor": "#edf0f5"}},
            }
            st.vega_lite_chart(spec, use_container_width=True)
            if not result.is_probability:
                st.caption("Điểm quyết định SVM không phải xác suất.")


def main() -> None:
    st.markdown(STYLE, unsafe_allow_html=True)
    st.title("Nhận diện vật thể")
    st.caption("So sánh SVM, KNN và Random Forest trên cùng một ảnh.")
    st.write("")

    image_column, result_column = st.columns([1, 1.65], gap="large")
    with image_column:
        st.subheader("Ảnh đầu vào")
        uploaded = st.file_uploader(
            "Chọn ảnh",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )
        contents = uploaded.getvalue() if uploaded is not None else None
        image_key = sha256(contents).hexdigest() if contents is not None else None
        if st.session_state.get("image_key") != image_key:
            st.session_state["image_key"] = image_key
            st.session_state.pop("results", None)

        image = None
        if contents is not None:
            try:
                image = decode_image(contents)
            except ValueError as error:
                st.error(str(error))
            else:
                st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)

        classify = st.button(
            "Phân loại",
            type="primary",
            disabled=image is None,
            use_container_width=True,
        )

    if classify and image is not None:
        with st.spinner("Đang phân loại…"):
            st.session_state["results"] = compare_image(image, MODELS, cached_model)

    with result_column:
        st.subheader("Kết quả so sánh")
        results = st.session_state.get("results", {})
        if not results:
            st.caption("Tải ảnh và chọn Phân loại để xem kết quả.")
        show_results(results)

    results = st.session_state.get("results", {})
    if results:
        st.divider()
        show_score_charts(results)


if __name__ == "__main__":
    main()
