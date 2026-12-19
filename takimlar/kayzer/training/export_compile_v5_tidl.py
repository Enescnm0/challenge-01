#!/usr/bin/env python3
"""
v5 NPU ONNX Graph Surgery (0 SiLU, 0 Split, 3x3+3x3 MaxPool, 6 raw Detect outputs)
+ TI AM67A C7x-MMA TIDL INT8 Derleme (kahverengi/ic-mekan + gokyuzu dengeli kalibrasyon)
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

PROJECT_ROOT = Path(".")
SRC_ONNX = PROJECT_ROOT / "models" / "gemstone_o1_tidl_yolov8n_320_relu_v5.onnx"
NPU_ONNX = PROJECT_ROOT / "models" / "gemstone_o1_tidl_yolov8n_320_relu_npu.onnx"
CALIB_DIR = PROJECT_ROOT / "datasets" / "tidl_calib_v5"
ARTIFACTS_DIR = PROJECT_ROOT / "models" / "tidl_artifacts_am67a_320_relu"


def build_tidl_friendly_onnx(src: Path, dst: Path) -> None:
    raw_outs = [
        "/model.22/cv2.0/cv2.0.2/Conv_output_0",
        "/model.22/cv2.1/cv2.1.2/Conv_output_0",
        "/model.22/cv2.2/cv2.2.2/Conv_output_0",
        "/model.22/cv3.0/cv3.0.2/Conv_output_0",
        "/model.22/cv3.1/cv3.1.2/Conv_output_0",
        "/model.22/cv3.2/cv3.2.2/Conv_output_0",
    ]
    tmp_extract = dst.with_suffix(".tmp.onnx")
    onnx.utils.extract_model(str(src), str(tmp_extract), ["images"], raw_outs)
    m = onnx.load(str(tmp_extract))
    tmp_extract.unlink(missing_ok=True)

    # Infer shapes so we know exact channel counts for Split -> 1x1 Conv
    m = onnx.shape_inference.infer_shapes(m)
    shape_map: dict[str, list[int]] = {}
    for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
        if vi.type.tensor_type.HasField("shape"):
            shape_map[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]

    new_nodes = []
    init_map = {init.name: init for init in m.graph.initializer}

    for node in m.graph.node:
        if node.op_type == "MaxPool":
            kshape = None
            for a in node.attribute:
                if a.name == "kernel_shape":
                    kshape = list(a.ints)
            if kshape == [5, 5]:
                mid = node.output[0] + "_mp3a"
                n1 = helper.make_node(
                    "MaxPool", [node.input[0]], [mid],
                    name=node.name + "_3x3a", kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1]
                )
                n2 = helper.make_node(
                    "MaxPool", [mid], [node.output[0]],
                    name=node.name + "_3x3b", kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1]
                )
                new_nodes.extend([n1, n2])
                continue

        if node.op_type == "Split":
            in_name = node.input[0]
            in_shape = shape_map.get(in_name)
            assert in_shape and len(in_shape) == 4, f"Missing shape for Split input {in_name}: {in_shape}"
            C_in = in_shape[1]
            # Get split sizes
            if len(node.input) > 1 and node.input[1] in init_map:
                splits = list(numpy_helper.to_array(init_map[node.input[1]]).astype(int))
            else:
                n_out = len(node.output)
                splits = [C_in // n_out] * n_out
            offset = 0
            for idx, (out_name, c_out) in enumerate(zip(node.output, splits)):
                w = np.zeros((c_out, C_in, 1, 1), dtype=np.float32)
                for i in range(c_out):
                    w[i, offset + i, 0, 0] = 1.0
                b = np.zeros((c_out,), dtype=np.float32)
                w_name = f"{node.name}_conv{idx}_W"
                b_name = f"{node.name}_conv{idx}_B"
                m.graph.initializer.append(numpy_helper.from_array(w, name=w_name))
                m.graph.initializer.append(numpy_helper.from_array(b, name=b_name))
                conv = helper.make_node(
                    "Conv", [in_name, w_name, b_name], [out_name],
                    name=f"{node.name}_conv{idx}", kernel_shape=[1, 1], strides=[1, 1], pads=[0, 0, 0, 0]
                )
                new_nodes.append(conv)
                offset += c_out
            continue

        new_nodes.append(node)

    del m.graph.node[:]
    m.graph.node.extend(new_nodes)
    del m.graph.value_info[:]
    m = onnx.shape_inference.infer_shapes(m)
    onnx.checker.check_model(m)
    onnx.save(m, str(dst))
    ops = {}
    for n in m.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    print(f"[GRAPH-V5] Saved {dst} | total_nodes={len(m.graph.node)} | ops={ops}", flush=True)


def letterbox(img: np.ndarray, imgsz: int = 320) -> np.ndarray:
    h, w = img.shape[:2]
    r = min(imgsz / h, imgsz / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (imgsz - nw) / 2.0, (imgsz - nh) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...])


def compile_tidl() -> None:
    import onnxruntime as ort

    tidl_tools_path = os.environ["TIDL_TOOLS_PATH"]
    if ARTIFACTS_DIR.exists():
        shutil.rmtree(ARTIFACTS_DIR)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    calib_imgs = sorted(CALIB_DIR.glob("*.jpg"))
    print(f"[TIDL-V5] Compiling {NPU_ONNX.name} with {len(calib_imgs)} balanced brown/indoor/sky calib frames...", flush=True)

    compile_options = {
        "tidl_tools_path": tidl_tools_path,
        "artifacts_folder": str(ARTIFACTS_DIR),
        "tensor_bits": 8,
        "accuracy_level": 1,
        "advanced_options:calibration_frames": len(calib_imgs),
        "advanced_options:calibration_iterations": 5,
    }
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(
        str(NPU_ONNX),
        providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
        provider_options=[compile_options, {}],
        sess_options=so,
    )
    inp_name = sess.get_inputs()[0].name
    for idx, p in enumerate(calib_imgs, 1):
        im = cv2.imread(str(p))
        sess.run(None, {inp_name: letterbox(im, 320)})
        if idx % 7 == 0 or idx == len(calib_imgs):
            print(f"  Calib {idx}/{len(calib_imgs)}: {p.name}", flush=True)
    print(f"[TIDL-V5] Compilation complete -> {ARTIFACTS_DIR}", flush=True)


if __name__ == "__main__":
    build_tidl_friendly_onnx(SRC_ONNX, NPU_ONNX)
    compile_tidl()
