#!/usr/bin/env python3
"""
T3 Gemstone Challenge-1: Edge AI — Cevrimdisi (Internetsiz) 4-TOPS NPU Degerlendirme Betigi
- T3 Gemstone O1 (TI AM67A) uzerinde TIDLExecutionProvider (C7x-MMA NPU) ile calisir.
- x86 gelistirme bilgisayarinda otomatik olarak CPUExecutionProvider yedegine gecer.
- test-seti/goruntuler ve test-seti/etiketler uzerinde mAP@0.5, Precision, Recall, F1,
  FPS, ortalama gecikme (ms) ve p95 gecikme (ms) olcup sonuc.json yazar.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def letterbox_clahe(img: np.ndarray, imgsz: int = 320, clahe=None) -> tuple[np.ndarray, float, float, float]:
    h, w = img.shape[:2]
    r = min(imgsz / h, imgsz / w)
    nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
    dw, dh = (imgsz - nw) // 2, (imgsz - nh) // 2

    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    if clahe is not None:
        ycrcb = cv2.cvtColor(resized, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = clahe.apply(ycrcb[:, :, 0])
        resized = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    canvas[dh:dh + nh, dw:dw + nw] = resized
    blob = cv2.dnn.blobFromImage(canvas, scalefactor=1.0 / 255.0, swapRB=True, crop=False)
    return blob, r, float(dw), float(dh)


def decode_rawhead_6(
    raw_outs: list[np.ndarray],
    orig_w: int,
    orig_h: int,
    ratio: float,
    dw: float,
    dh: float,
    imgsz: int = 320,
    conf_thres: float = 0.05,
    iou_thres: float = 0.45,
) -> list[tuple[float, float, float, float, float]]:
    conf_clamped = float(np.clip(conf_thres, 1e-6, 1.0 - 1e-6))
    logit_thres = float(np.log(conf_clamped / (1.0 - conf_clamped)))
    dfl_bins = np.arange(16, dtype=np.float32)

    box_by_hw: dict[tuple[int, int], np.ndarray] = {}
    cls_by_hw: dict[tuple[int, int], np.ndarray] = {}
    for arr in raw_outs:
        m = arr[0]
        hw = (int(m.shape[1]), int(m.shape[2]))
        if int(m.shape[0]) == 64:
            box_by_hw[hw] = m
        else:
            cls_by_hw[hw] = m

    all_x1, all_y1, all_x2, all_y2, all_sc = [], [], [], [], []
    for hw, box_map in box_by_hw.items():
        cls_map = cls_by_hw.get(hw)
        if cls_map is None:
            continue
        _, fh, fw = cls_map.shape
        stride = imgsz / float(fh)
        logits = cls_map[0]
        ys, xs = np.where(logits >= logit_thres)
        if ys.size == 0:
            continue

        sel_logits = logits[ys, xs].astype(np.float32)
        scores = 1.0 / (1.0 + np.exp(-sel_logits))

        raw_dfl = box_map[:, ys, xs].reshape(4, 16, -1).astype(np.float32)
        raw_dfl -= np.max(raw_dfl, axis=1, keepdims=True)
        exp_dfl = np.exp(raw_dfl)
        probs = exp_dfl / np.sum(exp_dfl, axis=1, keepdims=True)
        ltrb = np.sum(probs * dfl_bins[None, :, None], axis=1)

        ax = xs.astype(np.float32) + 0.5
        ay = ys.astype(np.float32) + 0.5
        x1 = np.clip(((ax - ltrb[0]) * stride - dw) / ratio, 0.0, orig_w - 1.0)
        y1 = np.clip(((ay - ltrb[1]) * stride - dh) / ratio, 0.0, orig_h - 1.0)
        x2 = np.clip(((ax + ltrb[2]) * stride - dw) / ratio, 0.0, orig_w - 1.0)
        y2 = np.clip(((ay + ltrb[3]) * stride - dh) / ratio, 0.0, orig_h - 1.0)

        all_x1.append(x1); all_y1.append(y1); all_x2.append(x2); all_y2.append(y2); all_sc.append(scores)

    if not all_sc:
        return []

    x1 = np.concatenate(all_x1); y1 = np.concatenate(all_y1)
    x2 = np.concatenate(all_x2); y2 = np.concatenate(all_y2)
    sc = np.concatenate(all_sc)

    nms_boxes = np.stack([x1, y1, np.maximum(1.0, x2 - x1), np.maximum(1.0, y2 - y1)], axis=1).tolist()
    idxs = cv2.dnn.NMSBoxes(nms_boxes, sc.tolist(), conf_thres, iou_thres)
    if len(idxs) == 0:
        return []

    dets = []
    for i in np.array(idxs).flatten():
        dets.append((float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i]), float(sc[i])))
    dets.sort(key=lambda d: d[4], reverse=True)
    return dets


def calc_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def load_gt_boxes(lbl_path: Path, w: int, h: int) -> list[tuple[float, float, float, float]]:
    if not lbl_path.is_file():
        return []
    boxes = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        _, xc, yc, bw, bh = map(float, parts)
        x1 = (xc - 0.5 * bw) * w
        y1 = (yc - 0.5 * bh) * h
        x2 = (xc + 0.5 * bw) * w
        y2 = (yc + 0.5 * bh) * h
        boxes.append((x1, y1, x2, y2))
    return boxes


def compute_ap50(all_preds: list[tuple[int, float, tuple[float, float, float, float]]],
                 gt_by_img: dict[int, list[tuple[float, float, float, float]]],
                 iou_thr: float = 0.50) -> float:
    total_gt = sum(len(v) for v in gt_by_img.values())
    if total_gt == 0 or not all_preds:
        return 0.0
    preds_sorted = sorted(all_preds, key=lambda x: x[1], reverse=True)
    matched = {k: [False] * len(v) for k, v in gt_by_img.items()}
    tp = np.zeros(len(preds_sorted), dtype=np.float64)
    fp = np.zeros(len(preds_sorted), dtype=np.float64)

    for idx, (img_id, _, pbox) in enumerate(preds_sorted):
        gts = gt_by_img.get(img_id, [])
        best_iou, best_j = 0.0, -1
        for j, gbox in enumerate(gts):
            if matched[img_id][j]:
                continue
            iou = calc_iou(pbox, gbox)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= iou_thr and best_j >= 0:
            tp[idx] = 1.0
            matched[img_id][best_j] = True
        else:
            fp[idx] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    rec = cum_tp / float(total_gt)
    prec = cum_tp / np.maximum(1e-9, cum_tp + cum_fp)

    # All-point interpolation AP
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx_chg = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx_chg + 1] - mrec[idx_chg]) * mpre[idx_chg + 1]))


def create_session(onnx_path: Path, artifacts_dir: Path) -> tuple[ort.InferenceSession, str]:
    import platform
    avail = ort.get_available_providers()
    is_arm = platform.machine().lower() in ("aarch64", "arm64")
    if is_arm and "TIDLExecutionProvider" in avail and (artifacts_dir / "subgraph_0_tidl_net.bin").is_file():
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        opts = [
            {
                "tidl_tools_path": "null",
                "artifacts_folder": str(artifacts_dir.resolve()),
                "core_number": int(os.environ.get("TIDL_CORE_NUMBER", "1")),
            },
            {},
        ]
        try:
            sess = ort.InferenceSession(str(onnx_path), sess_options=so,
                                        providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                        provider_options=opts)
            return sess, sess.get_providers()[0]
        except Exception as exc:
            print(f"[UYARI] TIDL baslatilamadi ({exc}), CPU yedegine geciliyor.", flush=True)

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    return sess, sess.get_providers()[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti", type=Path, required=True)
    ap.add_argument("--sonuc", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=Path("model/gemstone_o1_tidl_yolov8n_320_relu_npu.onnx"))
    ap.add_argument("--artifacts", type=Path, default=Path("model/tidl_artifacts_am67a_320_relu"))
    ap.add_argument("--conf-eval", type=float, default=0.50)
    args = ap.parse_args()

    sess, provider = create_session(args.model, args.artifacts)
    inp_name = sess.get_inputs()[0].name
    print(f"[DEGERLENDIR] Provider={provider} | Model={args.model.name}", flush=True)

    img_dir = args.test_seti / "goruntuler"
    lbl_dir = args.test_seti / "etiketler"
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not imgs:
        raise RuntimeError(f"Test goruntusu bulunamadi: {img_dir}")

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    # Warmup
    dummy = np.zeros((1, 3, 320, 320), dtype=np.float32)
    sess.run(None, {inp_name: dummy})

    all_preds: list[tuple[int, float, tuple[float, float, float, float]]] = []
    gt_by_img: dict[int, list[tuple[float, float, float, float]]] = {}
    latencies_ms: list[float] = []

    tp_op = fp_op = fn_op = 0

    for img_id, img_p in enumerate(imgs):
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        h, w = im.shape[:2]
        gts = load_gt_boxes(lbl_dir / f"{img_p.stem}.txt", w, h)
        gt_by_img[img_id] = gts

        t0 = time.perf_counter()
        blob, ratio, dw, dh = letterbox_clahe(im, 320, clahe)
        raw_outs = sess.run(None, {inp_name: blob})
        dets = decode_rawhead_6(raw_outs, w, h, ratio, dw, dh, imgsz=320, conf_thres=0.05, iou_thres=0.45)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        for x1, y1, x2, y2, sc in dets:
            all_preds.append((img_id, sc, (x1, y1, x2, y2)))

        # Operating-point Precision / Recall @ conf_eval
        op_dets = [d for d in dets if d[4] >= args.conf_eval]
        used_gt = [False] * len(gts)
        for x1, y1, x2, y2, _ in op_dets:
            best_i, best_j = 0.0, -1
            for j, gbox in enumerate(gts):
                if used_gt[j]:
                    continue
                iou = calc_iou((x1, y1, x2, y2), gbox)
                if iou > best_i:
                    best_i, best_j = iou, j
            if best_i >= 0.50 and best_j >= 0:
                tp_op += 1
                used_gt[best_j] = True
            else:
                fp_op += 1
        fn_op += sum(1 for u in used_gt if not u)

    map50 = compute_ap50(all_preds, gt_by_img, iou_thr=0.50)
    prec_op = tp_op / max(1, tp_op + fp_op)
    rec_op = tp_op / max(1, tp_op + fn_op)
    f1_op = 2.0 * prec_op * rec_op / max(1e-9, prec_op + rec_op)

    lat_arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(lat_arr))
    p95_ms = float(np.percentile(lat_arr, 95))
    fps = 1000.0 / max(1e-6, mean_ms)

    sonuc = {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": round(map50, 4),
        "fps": round(fps, 2),
        "gecikme_ort_ms": round(mean_ms, 2),
        "gecikme_p95_ms": round(p95_ms, 2),
        "ornek_sayisi": len(latencies_ms),
        "ek_metrikler": {
            "precision": round(prec_op, 4),
            "recall": round(rec_op, 4),
            "f1": round(f1_op, 4),
        },
    }
    args.sonuc.parent.mkdir(parents=True, exist_ok=True)
    args.sonuc.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[TAMAM] {json.dumps(sonuc, ensure_ascii=False)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
