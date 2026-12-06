"""Simple YOLO -> TFLite exporter for the Practical 12 homework.

Written to replace the week7 `export_yolo11n_esp32.py`, which is not in the repo.
Pipeline: PyTorch .pt -> ONNX (two outputs) -> onnx2tf -> TFLite.

Output files (in --output-dir):
  <stem>_fp32_<imgsz>.tflite        float32 reference
  <stem>_fp16_<imgsz>.tflite        float16 weights, float compute
  <stem>_int8_split_<imgsz>.tflite  full INT8 (int8 input, weights, activations, outputs) <- board candidate
  <stem>_int8w_dynamic_<imgsz>.tflite   INT8 weights, float activations (for comparison)
  <stem>_int8w_int16act_<imgsz>.tflite  INT8 weights, INT16 activations (for comparison)
  <stem>_compression_summary.json

The model has two outputs instead of the usual one:
  boxes  [1, 4, N]   distances left, top, right, bottom from the anchor point,
                     in grid cells (0..15)  -> decoded outside the model with
                     decode_boxes(): anchors and strides are fixed numbers
  scores [1, nc, N]  class confidence (0..1)
N = number of anchor points (1029 at 224 px: 28*28 + 14*14 + 7*7).

Why? In full INT8 every tensor stores integers -128..127 with ONE scale
(real = scale * (int - zero_point)), so a tensor with a wide range gets coarse steps.
* Scores (0..1) must not share a tensor with boxes (pixels): the scale would be
  set by the boxes and all confidences would round to 0 or ~1.
* Boxes in pixels (anchor + distance * stride, up to hundreds of px) give steps
  of many pixels -- bigger than a colony. Distances in grid cells (0..15) give
  steps of ~0.06 cell (~0.5 px on the finest 8 px grid).

Extra packages (not in pyproject.toml):
  uv pip install onnx2tf onnx onnxslim onnxruntime sng4onnx onnx_graphsurgeon tf_keras psutil ai-edge-litert

Usage:
  python export_yolo_esp32.py --model best.pt --data data.yaml --imgsz 224
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True, help="trained YOLO .pt checkpoint")
    p.add_argument("--data", type=Path, required=True, help="Ultralytics data.yaml (train images are used for calibration)")
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--representative-limit", type=int, default=128, help="max calibration images")
    p.add_argument("--output-dir", type=Path, default=Path("esp32_compression_artifacts"))
    return p.parse_args()


def letterbox(img: Image.Image, size: int) -> np.ndarray:
    """Resize keeping the aspect ratio, pad with grey like Ultralytics. Returns HWC float32 in 0..1."""
    w, h = img.size
    r = size / max(w, h)
    nw, nh = round(w * r), round(h * r)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(img.resize((nw, nh), Image.BILINEAR), ((size - nw) // 2, (size - nh) // 2))
    return np.asarray(canvas, dtype=np.float32) / 255.0


def calibration_images(data_yaml: Path, size: int, limit: int) -> np.ndarray:
    """Representative images for INT8 calibration, taken from the TRAIN split only."""
    cfg = yaml.safe_load(data_yaml.read_text())
    train_dir = Path(cfg["path"]) / cfg["train"]
    files = sorted(f for f in train_dir.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"})[:limit]
    return np.stack([letterbox(Image.open(f).convert("RGB"), size) for f in files])


class SplitOutputs(torch.nn.Module):
    """Wrap the YOLO network so it returns (box distances, scores) as two tensors.

    The standard Ultralytics head decodes boxes to pixels and concatenates them
    with the scores into one tensor. We replace that last step: return the raw
    distances (output of the DFL layer) and the sigmoid scores, never concatenated.
    (Slicing a concatenated tensor afterwards does not help: in INT8 a slice keeps
    the scale of the tensor it was cut from.)
    """

    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net
        detect = net.model[-1]
        detect.export = True  # head returns only the predictions
        detect._inference = lambda x: (detect.dfl(x["boxes"]), x["scores"].sigmoid())

    def forward(self, x):
        return self.net(x)  # (distances [1, 4, N] in grid cells, scores [1, nc, N])


def make_anchors(imgsz: int, strides=(8, 16, 32)) -> tuple[np.ndarray, np.ndarray]:
    """Anchor points (cell centres, in grid cells) and their strides, same order as YOLO."""
    points, stride_list = [], []
    for s in strides:
        n = imgsz // s
        yy, xx = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5, indexing="ij")
        points.append(np.stack([xx.ravel(), yy.ravel()], 1))
        stride_list.append(np.full(n * n, s, dtype=np.float32))
    return np.concatenate(points).astype(np.float32), np.concatenate(stride_list)


def decode_boxes(dist: np.ndarray, imgsz: int) -> np.ndarray:
    """[4, N] distances (left, top, right, bottom) in grid cells -> [N, 4] x1, y1, x2, y2 in pixels."""
    anchors, strides = make_anchors(imgsz)
    left, top, right, bottom = dist
    x1 = (anchors[:, 0] - left) * strides
    y1 = (anchors[:, 1] - top) * strides
    x2 = (anchors[:, 0] + right) * strides
    y2 = (anchors[:, 1] + bottom) * strides
    return np.stack([x1, y1, x2, y2], 1)


def export_onnx(model_path: Path, imgsz: int, onnx_path: Path) -> None:
    net = YOLO(str(model_path)).model.float().eval().fuse()
    wrapped = SplitOutputs(net).eval()
    dummy = torch.zeros(1, 3, imgsz, imgsz)
    torch.onnx.export(
        wrapped,
        dummy,
        str(onnx_path),
        input_names=["images"],
        output_names=["boxes", "scores"],
        opset_version=17,
        dynamo=False,
    )
    import onnx
    import onnxslim

    onnx.save(onnxslim.slim(onnx.load(str(onnx_path))), str(onnx_path))  # fold constants, simplify graph


def main() -> None:
    import onnx2tf

    args = parse_args()
    args.model, args.data = args.model.resolve(), args.data.resolve()
    out = args.output_dir.resolve()
    work = out / "_work"
    work.mkdir(parents=True, exist_ok=True)
    stem, size = args.model.stem, args.imgsz

    # 1) PyTorch -> ONNX
    onnx_path = work / f"{stem}_{size}.onnx"
    export_onnx(args.model, size, onnx_path)

    # 2) Calibration data for INT8 (NHWC, 0..1, the same preprocessing as inference)
    calib = calibration_images(args.data, size, args.representative_limit)
    calib_path = work / "calibration.npy"
    np.save(calib_path, calib)

    # onnx2tf checks the conversion on 20 sample images that it normally downloads
    # from GitHub into the current folder. We give it our own images instead
    # (and run the conversion from the _work folder so the file stays there).
    sample = np.stack([letterbox(Image.fromarray((c * 255).astype(np.uint8)), 128) for c in calib])
    sample = np.resize(sample, (20, 128, 128, 3)).astype(np.float32)
    np.save(work / "calibration_image_sample_data_20x128x128x3_float32.npy", sample)

    # 3) ONNX -> TFLite (float32, float16 and full INT8 in one call)
    tf_dir = work / "tf"
    os.chdir(work)
    onnx2tf.convert(
        input_onnx_file_path=str(onnx_path),
        output_folder_path=str(tf_dir),
        output_integer_quantized_tflite=True,
        custom_input_op_name_np_data_path=[["images", str(calib_path), [[[[0.0, 0.0, 0.0]]]], [[[[1.0, 1.0, 1.0]]]]]],
        input_quant_dtype="int8",
        output_quant_dtype="int8",
        non_verbose=True,
    )

    # 4) Copy the three files we need under clear names
    wanted = {
        "fp32": ("_float32.tflite", f"{stem}_fp32_{size}.tflite"),
        "fp16": ("_float16.tflite", f"{stem}_fp16_{size}.tflite"),
        "int8_split": ("_full_integer_quant.tflite", f"{stem}_int8_split_{size}.tflite"),
        # two extra variants for comparison (not the board candidate):
        "int8w_dynamic": ("_dynamic_range_quant.tflite", f"{stem}_int8w_dynamic_{size}.tflite"),
        "int8w_int16act": ("_full_integer_quant_with_int16_act.tflite", f"{stem}_int8w_int16act_{size}.tflite"),
    }
    summary = {"model": args.model.name, "imgsz": size, "calibration_images": int(len(calib)),
               "files": {}, "size_mib": {}, "failures": []}
    for key, (suffix, name) in wanted.items():
        found = list(tf_dir.glob(f"*{suffix}"))
        if not found:
            summary["failures"].append(f"{key}: no *{suffix} produced")
            continue
        shutil.copy(found[0], out / name)
        summary["files"][key] = name
        summary["size_mib"][name] = round((out / name).stat().st_size / 1024**2, 3)
    summary["size_mib"]["original .pt"] = round(args.model.stat().st_size / 1024**2, 3)

    (out / f"{stem}_compression_summary.json").write_text(json.dumps(summary, indent=2))
    shutil.rmtree(work, ignore_errors=True)  # intermediate files (~70 MB) are not needed
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
