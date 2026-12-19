"""Export Ultralytics YOLO11n to INT8 LiteRT (.tflite) for eyePhone Android.

Usage (on Colab / Kaggle / any Python >=3.10 environment):
    pip install ultralytics tensorflow
    python ml/export_yolo11n.py --imgsz 320

By default this exports the CPU-first 320x320 INT8 model (`yolo11n_int8.tflite`)
to `android/app/src/main/assets/models/yolo11n_int8.tflite`.
"""

import argparse
from pathlib import Path
import shutil


def export_model(weights: str, imgsz: int, output_path: Path) -> None:
    from ultralytics import YOLO  # Imported lazily so --help works without deps

    # Load the pretrained YOLO checkpoint for mobile deployment.
    # Request INT8 quantization to reduce model storage requirements.
    # Android also supports raw predictions when built-in NMS is unavailable.
    model = YOLO(weights)
    exported = Path(
        model.export(
            format="tflite",
            imgsz=imgsz,
            int8=True,
            nms=True,
        )
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported, output_path)
    print(f"Exported INT8 LiteRT model ({imgsz}x{imgsz}) -> {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO11n INT8 TFLite for eyePhone.")
    parser.add_argument("--weights", default="yolo11n.pt", help="Ultralytics weights path or name.")
    parser.add_argument(
        "--imgsz",
        type=int,
        default=320,
        choices=[320, 640],
        help="Input resolution (320 recommended for CPU-only baseline; 640 for GPU/NPU).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("android/app/src/main/assets/models/yolo11n_int8.tflite"),
        help="Destination path inside Android assets.",
    )
    args = parser.parse_args()
    export_model(args.weights, args.imgsz, args.out)


if __name__ == "__main__":
    main()
