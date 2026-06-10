import functools
import json
import joblib
import numpy as np
import gradio as gr

# ── Model loading ─────────────────────────────────────────────────────────────

try:
    model = joblib.load("best_model_LR.pkl")
    scaler = joblib.load("scaler.pkl")
except FileNotFoundError as e:
    raise RuntimeError(
        "Model files not found. Make sure best_model_LR.pkl and scaler.pkl "
        "are in the same directory as app.py."
    ) from e

with open("assets/features.json") as f:
    SELECTED_FEATURES: list[str] = json.load(f)

# ── Feature metadata ──────────────────────────────────────────────────────────

FEATURE_LABELS: dict[str, str] = {
    "radius_mean":           "Mean Radius (Size of Nucleus)",
    "compactness_mean":      "Compactness (Smoothness of Edges)",
    "concavity_mean":        "Concavity (Indentation Level)",
    "concave_points_mean":   "Concave Points (Sharp Indentations)",
    "symmetry_mean":         "Mean Symmetry Score",
    "texture_se":            "Texture Standard Error",
    "perimeter_se":          "Perimeter Standard Error",
    "radius_worst":          "Worst Radius Measurement",
    "texture_worst":         "Worst Texture Measurement",
    "smoothness_worst":      "Worst Smoothness",
    "compactness_worst":     "Worst Compactness",
    "concavity_worst":       "Worst Concavity",
    "concave_points_worst":  "Worst Concave Points",
    "symmetry_worst":        "Worst Symmetry",
}

FEATURE_RANGES: dict[str, tuple[float, float]] = {
    "radius_mean":           (6.0,  28.0),
    "compactness_mean":      (0.0,   1.0),
    "concavity_mean":        (0.0,   1.0),
    "concave_points_mean":   (0.0,   1.0),
    "symmetry_mean":         (0.1,   0.4),
    "texture_se":            (0.0,   5.0),
    "perimeter_se":          (0.0,  22.0),
    "radius_worst":          (7.0,  36.0),
    "texture_worst":         (10.0, 50.0),
    "smoothness_worst":      (0.05,  0.25),
    "compactness_worst":     (0.0,   1.2),
    "concavity_worst":       (0.0,   1.5),
    "concave_points_worst":  (0.0,   0.3),
    "symmetry_worst":        (0.1,   1.0),
}


def _default(feature: str) -> float:
    lo, hi = FEATURE_RANGES[feature]
    return round((lo + hi) / 2, 2)


# ── Prediction ────────────────────────────────────────────────────────────────

def predict(*values: float) -> tuple[str, str, str]:
    x = np.array(values, dtype=float).reshape(1, -1)
    x_scaled = scaler.transform(x)
    pred = model.predict(x_scaled)[0]
    prob_malignant: float = model.predict_proba(x_scaled)[0][1]
    label = "🩺 Malignant" if pred == 1 else "🌸 Benign"
    prob_str = f"{prob_malignant:.4f}"
    pct_str = f"{prob_malignant * 100:.2f}%"
    return label, prob_str, pct_str


# ── UI ────────────────────────────────────────────────────────────────────────

CSS = """
#predict-btn {
    background: linear-gradient(to right, #ff4081, #f50057);
    color: white;
    font-weight: bold;
    border-radius: 12px;
    padding: 12px;
    transition: transform 0.2s ease, background 0.2s ease;
}
#predict-btn:hover {
    transform: scale(1.05);
    background: linear-gradient(to right, #f50057, #c51162);
}
"""


def build_ui() -> gr.Blocks:
    sliders: list[gr.Slider] = []

    with gr.Blocks(theme=gr.themes.Soft(), css=CSS) as demo:
        gr.Markdown(
            "<h1 style='text-align:center;color:#c2185b;'>🎗 BREAST CANCER PREDICTION</h1>"
        )
        gr.Markdown(
            "<p style='text-align:center;'>"
            "Provide the diagnostic measurements below.<br>"
            "This ML model predicts whether the tumor is <b>Benign</b> or <b>Malignant</b>."
            "</p>"
        )
        gr.Markdown(
            "<p style='text-align:center;color:#b00020;font-size:16px;'>"
            "⚠ This is an AI-based prediction tool. "
            "Always consult qualified medical professionals."
            "</p>"
        )

        gr.Markdown("### 🩺 Input Features")

        for i in range(0, len(SELECTED_FEATURES), 2):
            with gr.Row():
                for feature in SELECTED_FEATURES[i : i + 2]:
                    lo, hi = FEATURE_RANGES[feature]
                    default = _default(feature)
                    with gr.Column():
                        slider = gr.Slider(
                            label=FEATURE_LABELS[feature],
                            minimum=lo,
                            maximum=hi,
                            value=default,
                            step=0.01,
                            interactive=True,
                        )
                        reset_btn = gr.Button("↻ Reset", size="sm")
                        # Use a closure-captured default so no hidden inputs needed
                        reset_btn.click(
                            fn=functools.partial(lambda d: d, default),
                            inputs=[],
                            outputs=slider,
                        )
                        sliders.append(slider)

        predict_btn = gr.Button("🔍 Predict", variant="primary", elem_id="predict-btn")

        with gr.Row():
            out_label   = gr.Textbox(label="Predicted Label", interactive=False)
            out_prob    = gr.Textbox(label="Malignant Probability (0–1)", interactive=False)
            out_percent = gr.Textbox(label="Probability (%)", interactive=False)

        predict_btn.click(
            fn=predict,
            inputs=sliders,
            outputs=[out_label, out_prob, out_percent],
        )

    return demo


demo = build_ui()

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
