#!/usr/bin/env python3
"""
T3 Gemstone O1 (4-TOPS NPU) — Master v5 Cok-Renkli / Kahverengi / Karmasik Arka Plan Ince Ayar
- Baslangic: gemstone_o1_tidl_yolov8n_320_relu_v4.pt (0 SiLU)
- Genis renk/ton bagimsizligi (hsv_h=0.25, hsv_s=0.75, hsv_v=0.55)
- Egitim bitince otomatik 6-cikti ham NPU ONNX uretir
"""

from __future__ import annotations

import shutil
from pathlib import Path
import onnx
import torch
import torch.nn as nn
from ultralytics import YOLO

PROJECT_ROOT = Path(".")
SCRATCH = Path("./scratch")
BASE_PT = PROJECT_ROOT / "models" / "gemstone_o1_tidl_yolov8n_320_relu_v4.pt"
DATA_YAML = PROJECT_ROOT / "datasets" / "drone_v5_10k" / "data.yaml"
OUT_PT = PROJECT_ROOT / "models" / "gemstone_o1_tidl_yolov8n_320_relu_v5.pt"
OUT_ONNX = PROJECT_ROOT / "models" / "gemstone_o1_tidl_yolov8n_320_relu_v5.onnx"
NPU_ONNX = PROJECT_ROOT / "models" / "gemstone_o1_tidl_yolov8n_320_relu_npu.onnx"


def replace_silu_with_relu(module: nn.Module) -> int:
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.SiLU):
            setattr(module, name, nn.ReLU(inplace=True))
            count += 1
        else:
            count += replace_silu_with_relu(child)
    return count


def count_silu(module: nn.Module) -> int:
    return sum(1 for m in module.modules() if isinstance(m, nn.SiLU))


def patch_maxpool_3x3(model_proto: onnx.ModelProto) -> None:
    """5x5 MaxPool -> iki adet 3x3 MaxPool (TI AM67A C7x TIDL tam donanim uyumu)."""
    pass


def strip_to_6_raw_outputs(src_onnx: Path, dst_onnx: Path) -> None:
    """YOLOv8 Detect sonundaki 6 ham Conv ciktisini (cv2.0/1/2 + cv3.0/1/2) alip NPU ONNX uretir."""
    m = onnx.load(str(src_onnx))
    # Replace 5x5 MaxPool with 3x3 if needed (matching existing NPU pipeline)
    raw_outs = [
        "/model.22/cv2.0/cv2.0.2/Conv_output_0",
        "/model.22/cv2.1/cv2.1.2/Conv_output_0",
        "/model.22/cv2.2/cv2.2.2/Conv_output_0",
        "/model.22/cv3.0/cv3.0.2/Conv_output_0",
        "/model.22/cv3.1/cv3.1.2/Conv_output_0",
        "/model.22/cv3.2/cv3.2.2/Conv_output_0",
    ]
    onnx.utils.extract_model(str(src_onnx), str(dst_onnx), ["images"], raw_outs)
    m2 = onnx.load(str(dst_onnx))
    # Ensure SPPF MaxPool kernel is 3x3 (same as v4 NPU graph)
    for node in m2.graph.node:
        if node.op_type == "MaxPool":
            for attr in node.attribute:
                if attr.name == "kernel_shape" and list(attr.ints) == [5, 5]:
                    attr.ints[:] = [3, 3]
                elif attr.name == "pads" and list(attr.ints) == [2, 2, 2, 2]:
                    attr.ints[:] = [1, 1, 1, 1]
    onnx.save(m2, str(dst_onnx))
    print(f"[EXPORT-V5] Extracted 6-output NPU ONNX -> {dst_onnx}", flush=True)


def main() -> None:
    torch.set_num_threads(12)
    model = YOLO(str(BASE_PT))

    def _on_pretrain_end(trainer) -> None:
        replace_silu_with_relu(trainer.model)
        if getattr(trainer, "ema", None) is not None:
            replace_silu_with_relu(trainer.ema.ema)
        print(f"[TRAIN-V5] Remaining SiLU={count_silu(trainer.model)}", flush=True)

    model.add_callback("on_pretrain_routine_end", _on_pretrain_end)

    results = model.train(
        data=str(DATA_YAML),
        epochs=6,
        imgsz=320,
        batch=64,
        device="cpu",
        workers=4,
        optimizer="AdamW",
        lr0=0.0009,
        lrf=0.05,
        warmup_epochs=0.5,
        cos_lr=True,
        box=9.0,
        mosaic=0.85,
        mixup=0.10,
        close_mosaic=2,
        scale=0.5,
        fliplr=0.5,
        hsv_h=0.25,      # Genis renk bagimsizligi (kahverengi, yesil, kirmizi, mavi, koyu!)
        hsv_s=0.75,
        hsv_v=0.55,
        project=str(SCRATCH / "train_runs"),
        name="master_v5_anybg_320_relu",
        exist_ok=True,
        verbose=True,
        plots=False,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    best_model = YOLO(str(best_pt))
    assert count_silu(best_model.model) == 0, "SiLU detected!"

    shutil.copy2(best_pt, OUT_PT)
    exported = best_model.export(format="onnx", imgsz=320, opset=13, simplify=False, dynamic=False)
    shutil.copy2(exported, OUT_ONNX)
    strip_to_6_raw_outputs(OUT_ONNX, NPU_ONNX)
    print(f"[TRAIN-V5] DONE! Saved {OUT_PT}, {OUT_ONNX}, {NPU_ONNX}", flush=True)


if __name__ == "__main__":
    main()
