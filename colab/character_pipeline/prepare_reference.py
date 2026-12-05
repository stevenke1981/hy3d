"""Generate alpha and clean RGB reference images for HY3D on CPU."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


def remove_background(image, inference):
    resized = image.resize((320, 320), Image.Resampling.LANCZOS)
    pixels = np.asarray(resized, dtype=np.float32)
    pixels /= max(float(pixels.max()), 1.0)
    pixels = (pixels - np.array([0.485, 0.456, 0.406], dtype=np.float32))
    pixels /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
    tensor = np.ascontiguousarray(pixels.transpose((2, 0, 1))[None])
    prediction = inference.run(None, {inference.get_inputs()[0].name: tensor})[0][0, 0]
    spread = float(prediction.max() - prediction.min())
    if spread < 0.2:
        raise ValueError("Foreground and background could not be distinguished")
    confidence = (prediction - prediction.min()) / spread
    confidence = np.clip((confidence - 0.20) / 0.67, 0.0, 1.0)
    alpha = Image.fromarray(np.rint(confidence * 255).astype(np.uint8))
    alpha = alpha.resize(image.size, Image.Resampling.LANCZOS)
    foreground = image.copy()
    foreground.putalpha(alpha)
    return foreground


def square_reference(cutout):
    alpha = cutout.getchannel("A")
    bounds = alpha.getbbox()
    if not bounds:
        raise ValueError("No foreground survived segmentation")
    foreground = cutout.crop(bounds)
    foreground.thumbnail((435, 435), Image.Resampling.LANCZOS)
    square = Image.new("RGB", (512, 512), "white")
    offset = ((512 - foreground.width) // 2, (512 - foreground.height) // 2)
    square.paste(foreground, offset, foreground.getchannel("A"))
    return square


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Path to rembg u2netp.onnx")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("images", type=Path, nargs="+")
    options = parser.parse_args()
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 3
    session_options.inter_op_num_threads = 1
    inference = ort.InferenceSession(
        str(options.model), sess_options=session_options, providers=["CPUExecutionProvider"],
    )
    for directory in ("rgba", "rgb-black", "rgb-white", "comfy-white"):
        (options.output_dir / directory).mkdir(parents=True, exist_ok=True)
    evidence = []
    for path in options.images:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        cutout = remove_background(image, inference)
        filename = path.with_suffix(".png").name
        cutout.save(options.output_dir / "rgba" / filename)
        for color in ("black", "white"):
            flattened = Image.new("RGB", cutout.size, color)
            flattened.paste(image, mask=cutout.getchannel("A"))
            flattened.save(options.output_dir / f"rgb-{color}" / filename)
        square_reference(cutout).save(options.output_dir / "comfy-white" / filename)
        alpha = np.asarray(cutout.getchannel("A"))
        evidence.append({
            "source": path.name,
            "source_sha256": digest(path),
            "width": image.width,
            "height": image.height,
            "alpha_bounds": cutout.getbbox(),
            "transparent_percent": round(float(100 * np.count_nonzero(alpha == 0) / alpha.size), 2),
            "rgba_sha256": digest(options.output_dir / "rgba" / filename),
            "comfy_white_sha256": digest(options.output_dir / "comfy-white" / filename),
        })
        print(f"{filename} {image.width}x{image.height} alpha_bounds={cutout.getbbox()}", flush=True)
    manifest = {"model_sha256": digest(options.model), "provider": inference.get_providers(), "images": evidence}
    (options.output_dir / "mask-validation.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
