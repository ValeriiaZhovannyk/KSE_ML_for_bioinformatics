"""Colony counter: a small Gradio app on top of the fine-tuned YOLO11n model.

Run from this folder:
    python app.py
then open http://127.0.0.1:7860 in the browser.
"""
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from ultralytics import YOLO

HERE = Path(__file__).parent
MODEL_PATH = HERE / "outputs" / "colony_model.pt"
SETTINGS = (HERE / "outputs" / "model_settings.txt").read_text().split()
IMG_SIZE, BEST_CONF = int(SETTINGS[0]), float(SETTINGS[1])  # chosen in the notebook

model = YOLO(str(MODEL_PATH))


def count_colonies(image, conf, invert=False):
    """Return (image with boxes, text with the count)."""
    if image is None:
        return None, "Upload a plate photo first."
    image = Image.fromarray(image).convert("RGB")
    # The model was trained on bright colonies on a dark background.
    # For dark colonies on a light plate, invert the colours before detection.
    model_input = ImageOps.invert(image) if invert else image
    result = model.predict(model_input, imgsz=IMG_SIZE, conf=conf, max_det=1000,
                           device="cpu", verbose=False)[0]
    boxes = result.boxes.xyxy.numpy()
    scores = result.boxes.conf.numpy()

    drawn = image.copy()
    draw = ImageDraw.Draw(drawn)
    line = max(2, image.width // 400)
    for (x1, y1, x2, y2), s in zip(boxes, scores):
        color = "lime" if s >= 0.5 else "orange"  # orange = model is unsure
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line)

    n_sure = int((scores >= 0.5).sum())
    text = (f"Colonies: {len(boxes)}\n"
            f"  confident (score >= 0.5, green): {n_sure}\n"
            f"  unsure (orange): {len(boxes) - n_sure}\n"
            f"Inference time: {sum(result.speed.values()):.0f} ms")
    return np.array(drawn), text


examples = [[str(p), BEST_CONF, p.name.startswith("WIN")] for p in sorted((HERE / "examples").glob("*"))]

demo = gr.Interface(
    fn=count_colonies,
    inputs=[
        gr.Image(label="Petri dish photo"),
        gr.Slider(0.05, 0.9, value=BEST_CONF, step=0.05, label="Confidence threshold"),
        gr.Checkbox(label="Dark colonies on a light plate (invert colours)"),
    ],
    outputs=[gr.Image(label="Detected colonies"), gr.Textbox(label="Result")],
    title="Bacterial colony counter",
    description=("YOLO11n (COCO-pretrained, fine-tuned on 24 of my labelled plates). "
                 "Lower the threshold to find more colonies, raise it to remove false ones. "
                 "Tick the checkbox if the colonies are darker than the agar."),
    examples=examples,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
