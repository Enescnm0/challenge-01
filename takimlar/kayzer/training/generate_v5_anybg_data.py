#!/usr/bin/env python3
"""
v5-10K Master Multi-Background + Aerial Drone Veri Uretici (11,164 Gorsel)
==========================================================================
- 5,960 gercek havadan/acik-alan (S500/F450 + Seraphim + Roboflow UAV) gorsel (symlink, 0 ek disk!)
- 3,500 kahverengi/ahsap/fayans/dolap/agac/toprak/havadan-zemin/cok-renkli siki-kutulu sentetik drone
-   600 dronsuz zorlu negatif arka plan (sifir yanlis alarm!)
- Toplam Egitim: 10,060 gorsel | Dogrulama: 1,104 gorsel (804 gercek + 300 karmasik/kahverengi)
- 40 dengeli TIDL INT8 kalibrasyon karesi (%50 kahverengi/koyu/ic-mekan + %50 gokyuzu/havadan)
"""

from __future__ import annotations

import os
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(".")
V3_DIR = PROJECT_ROOT / "datasets" / "drone_v3_master"
ORIG_DIR = PROJECT_ROOT / "datasets" / "gemstone_air2air"
OUT_DIR = PROJECT_ROOT / "datasets" / "drone_v5_10k"
CALIB_DIR = PROJECT_ROOT / "datasets" / "tidl_calib_v5"

REAL_LAB_PHOTOS = [
    Path("/tmp/live_calib_after.jpg"),
    Path("./data/sample_bg.jpg"),
]


def extract_drone_cutouts(max_cutouts: int = 320) -> list[tuple[np.ndarray, np.ndarray]]:
    cutouts: list[tuple[np.ndarray, np.ndarray]] = []
    sources = list(sorted((ORIG_DIR / "images/train").glob("*.*")))
    v3_imgs = sorted((V3_DIR / "images/train").glob("rw_drone_*.jpg"))[::2]
    s500_imgs = sorted((V3_DIR / "images/train").glob("s500_*.jpg"))
    sources.extend(v3_imgs)
    sources.extend(s500_imgs)
    random.shuffle(sources)

    for img_p in sources:
        if len(cutouts) >= max_cutouts:
            break
        lbl_p = img_p.parent.parent.parent / "labels" / "train" / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        lines = [l.strip() for l in lbl_p.read_text().splitlines() if l.strip()]
        if len(lines) != 1:
            continue
        parts = lines[0].split()
        if len(parts) != 5:
            continue
        _, xc, yc, bw, bh = map(float, parts)
        if bw < 0.05 or bh < 0.04 or bw > 0.68 or bh > 0.68:
            continue

        im = cv2.imread(str(img_p))
        if im is None:
            continue
        H, W = im.shape[:2]
        x1 = max(0, int((xc - 0.55 * bw) * W))
        y1 = max(0, int((yc - 0.55 * bh) * H))
        x2 = min(W, int((xc + 0.55 * bw) * W))
        y2 = min(H, int((yc + 0.55 * bh) * H))
        crop = im[y1:y2, x1:x2]
        ch, cw = crop.shape[:2]
        if ch < 22 or cw < 22:
            continue

        border = np.concatenate([crop[0, :], crop[-1, :], crop[:, 0], crop[:, -1]], axis=0).astype(np.float32)
        bg_std = float(np.mean(np.std(border, axis=0)))
        if bg_std > 30.0:
            continue
        bg_med = np.median(border, axis=0)

        diff = np.linalg.norm(crop.astype(np.float32) - bg_med[None, None, :], axis=2)
        thr = max(18.0, min(42.0, bg_std * 2.2 + 16.0))
        mask = (diff > thr).astype(np.uint8) * 255
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k3)

        fg_ratio = float(np.mean(mask > 0))
        if fg_ratio < 0.08 or fg_ratio > 0.82:
            continue

        ys, xs = np.where(mask > 0)
        if ys.size < 36:
            continue
        ty1, ty2 = max(0, int(ys.min()) - 2), min(ch, int(ys.max()) + 3)
        tx1, tx2 = max(0, int(xs.min()) - 2), min(cw, int(xs.max()) + 3)
        tight_crop = crop[ty1:ty2, tx1:tx2].copy()
        tight_mask = cv2.GaussianBlur(mask[ty1:ty2, tx1:tx2].astype(np.float32) / 255.0, (3, 3), 0.7)
        cutouts.append((tight_crop, tight_mask))

    print(f"[V5-10K] Extracted {len(cutouts)} tight-masked drone cutouts.", flush=True)
    return cutouts


def load_lab_bgs() -> list[np.ndarray]:
    bgs = [cv2.imread(str(p)) for p in REAL_LAB_PHOTOS if p.exists()]
    bgs = [b for b in bgs if b is not None]
    print(f"[V5-10K] Loaded {len(bgs)} real lab/room photos.", flush=True)
    return bgs


def random_crop_lab(lab_imgs: list[np.ndarray], w: int = 480, h: int = 360) -> np.ndarray:
    im = random.choice(lab_imgs)
    H, W = im.shape[:2]
    scale = random.uniform(0.40, 1.0)
    cw, ch = max(160, int(W * scale)), max(120, int(H * scale))
    x1 = random.randint(0, max(0, W - cw))
    y1 = random.randint(0, max(0, H - ch))
    crop = cv2.resize(im[y1:y1 + ch, x1:x1 + cw], (w, h), interpolation=cv2.INTER_LINEAR)
    if random.random() < 0.5:
        crop = cv2.flip(crop, 1)
    if random.random() < 0.70:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-30, 30)) % 180.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.50, 1.70), 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.50, 1.25), 0, 255)
        crop = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return crop


def make_textured_color_bg(w: int = 480, h: int = 360) -> np.ndarray:
    """Kahverengi ahsap, fayans, toprak/tarla (havadan zemin), agac/orman, gri asfalt/beton ve rastgele renkler."""
    p = random.random()
    if p < 0.35:
        # Kahverengi / ahsap / toprak / bej (BGR)
        b = random.randint(25, 115)
        g = random.randint(int(b * 1.1), min(175, int(b * 1.65 + 25)))
        r = random.randint(int(g * 1.05), min(215, int(g * 1.45 + 30)))
    elif p < 0.58:
        # Yesil / agac / orman / tarla (havadan gorunum!)
        b = random.randint(20, 90)
        g = random.randint(55, 165)
        r = random.randint(25, 115)
    elif p < 0.78:
        # Koyu gri / asfalt / bina / koyu dolap
        v = random.randint(28, 135)
        b, g, r = v + random.randint(-12, 12), v + random.randint(-12, 12), v + random.randint(-12, 12)
    else:
        # Herhangi canli/karma renk
        b, g, r = random.randint(25, 225), random.randint(25, 225), random.randint(25, 225)

    base = np.array([np.clip(b, 15, 240), np.clip(g, 15, 240), np.clip(r, 15, 240)], dtype=np.float32)
    bg = np.tile(base, (h, w, 1))

    style = random.choice(["wood", "tiles", "clutter", "foliage", "aerial_ground"])
    if style == "wood":
        freq = random.uniform(0.03, 0.14)
        coord = np.arange(h if random.random() < 0.5 else w, dtype=np.float32)
        wave = (np.sin(coord * freq) * 14.0 + np.sin(coord * freq * 2.7) * 7.0)
        bg += wave[:, None, None] if wave.shape[0] == h else wave[None, :, None]
    elif style == "tiles":
        sx, sy = random.randint(45, 110), random.randint(40, 95)
        grout = np.clip(base - random.uniform(25, 55), 5, 250).tolist()
        for x in range(0, w, sx):
            cv2.line(bg, (x, 0), (x, h), grout, random.randint(1, 2))
        for y in range(0, h, sy):
            cv2.line(bg, (0, y), (w, y), grout, random.randint(1, 2))
    elif style in ("foliage", "aerial_ground"):
        low1 = np.random.normal(0, 32.0, (h // 10, w // 10, 3)).astype(np.float32)
        low2 = np.random.normal(0, 16.0, (h // 4, w // 4, 3)).astype(np.float32)
        bg += cv2.resize(low1, (w, h), interpolation=cv2.INTER_LINEAR)
        bg += cv2.resize(low2, (w, h), interpolation=cv2.INTER_LINEAR)
        if style == "aerial_ground":
            # Havadan yol/tarla siniri cizgisi
            road_c = np.clip(base + random.uniform(-45, 45), 20, 230).tolist()
            cv2.line(bg, (random.randint(0, w), 0), (random.randint(0, w), h), road_c, random.randint(8, 28))
    else:
        for _ in range(random.randint(4, 12)):
            c = np.clip(base + np.random.randint(-65, 65, size=3), 10, 245).tolist()
            x1, y1 = random.randint(0, w - 35), random.randint(0, h - 35)
            x2, y2 = min(w, x1 + random.randint(30, w // 2)), min(h, y1 + random.randint(30, h // 2))
            cv2.rectangle(bg, (x1, y1), (x2, y2), c, -1)
            cv2.rectangle(bg, (x1, y1), (x2, y2), np.clip(np.array(c) - 35, 0, 255).tolist(), random.randint(1, 2))

    gx = np.linspace(random.uniform(-26, 26), random.uniform(-26, 26), w, dtype=np.float32)[None, :, None]
    gy = np.linspace(random.uniform(-22, 22), random.uniform(-22, 22), h, dtype=np.float32)[:, None, None]
    noise = np.random.normal(0, random.uniform(3.0, 8.5), (h, w, 3)).astype(np.float32)
    return np.clip(bg + gx + gy + noise, 0, 255).astype(np.uint8)


def extract_non_sky_real_bgs(max_bgs: int = 260) -> list[np.ndarray]:
    bgs: list[np.ndarray] = []
    imgs = sorted((V3_DIR / "images/train").glob("ser_train_*.jpg"))[::5]
    random.shuffle(imgs)
    for p in imgs:
        if len(bgs) >= max_bgs:
            break
        im = cv2.imread(str(p))
        if im is None:
            continue
        if float(im.mean()) > 175.0 and float(im.std()) < 35.0:
            continue
        H, W = im.shape[:2]
        lbl_p = V3_DIR / "labels/train" / f"{p.stem}.txt"
        mask = np.zeros((H, W), dtype=np.uint8)
        has_box = False
        if lbl_p.exists():
            for l in lbl_p.read_text().splitlines():
                ps = l.split()
                if len(ps) == 5:
                    _, xc, yc, bw, bh = map(float, ps)
                    bx1, by1 = max(0, int((xc - bw/2)*W) - 8), max(0, int((yc - bh/2)*H) - 8)
                    bx2, by2 = min(W - 1, int((xc + bw/2)*W) + 8), min(H - 1, int((yc + bh/2)*H) + 8)
                    cv2.rectangle(mask, (bx1, by1), (bx2, by2), 255, -1)
                    has_box = True
        clean = cv2.inpaint(im, mask, 5, cv2.INPAINT_TELEA) if has_box else im
        bgs.append(cv2.resize(clean, (480, 360)))
    print(f"[V5-10K] Selected {len(bgs)} non-sky real outdoor/aerial-ground backgrounds.", flush=True)
    return bgs


def composite_drone(bg: np.ndarray, crop: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, tuple[float, float, float, float] | None]:
    H, W = bg.shape[:2]
    target_w = int(W * random.uniform(0.06, 0.38))
    scale = target_w / max(1.0, float(crop.shape[1]))
    target_h = max(12, int(round(crop.shape[0] * scale)))
    if target_w >= W - 12 or target_h >= H - 12:
        return bg, None

    c_res = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    a_res = cv2.resize(alpha, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    ang = random.uniform(-22.0, 22.0)
    M = cv2.getRotationMatrix2D((target_w / 2.0, target_h / 2.0), ang, 1.0)
    c_rot = cv2.warpAffine(c_res, M, (target_w, target_h), borderMode=cv2.BORDER_REFLECT)
    a_rot = cv2.warpAffine(a_res, M, (target_w, target_h), borderValue=0.0)

    px = random.randint(6, W - target_w - 6)
    py = random.randint(6, H - target_h - 6)
    roi = bg[py:py + target_h, px:px + target_w].astype(np.float32)

    gain = random.uniform(0.60, 1.35)
    bias = random.uniform(-25.0, 25.0)
    c_rot_f = np.clip(c_rot.astype(np.float32) * gain + bias, 0, 255)
    if random.random() < 0.25:
        k = random.choice([3, 5])
        c_rot_f = cv2.GaussianBlur(c_rot_f, (k, k), 0.85)

    a3 = np.clip(a_rot[:, :, None], 0.0, 1.0)
    blended = (c_rot_f * a3 + roi * (1.0 - a3)).astype(np.uint8)
    out = bg.copy()
    out[py:py + target_h, px:px + target_w] = blended

    ys, xs = np.where(a_rot > 0.35)
    if ys.size < 16:
        return bg, None
    bx1, bx2 = px + int(xs.min()), px + int(xs.max())
    by1, by2 = py + int(ys.min()), py + int(ys.max())
    bw_n, bh_n = (bx2 - bx1) / float(W), (by2 - by1) / float(H)
    if bw_n < 0.02 or bh_n < 0.015:
        return bg, None
    return out, ((bx1 + bx2) / (2.0 * W), (by1 + by2) / (2.0 * H), bw_n, bh_n)


def main() -> None:
    random.seed(10500)
    np.random.seed(10500)

    # Eski gecici veri setlerini temizle (disk alani ac)
    for old in [PROJECT_ROOT / "datasets" / "drone_v4_tight", PROJECT_ROOT / "datasets" / "drone_v5_anybg", OUT_DIR, CALIB_DIR]:
        if old.exists():
            shutil.rmtree(old)
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)
    CALIB_DIR.mkdir(parents=True, exist_ok=True)

    cutouts = extract_drone_cutouts(max_cutouts=320)
    lab_imgs = load_lab_bgs()
    nonsky_bgs = extract_non_sky_real_bgs(max_bgs=260)

    # 1) TUM 5,960 gercek havadan/acik-alan egitim gorsellerini SYMLINK ile bagla (0 MB ek disk!)
    v3_tr = sorted((V3_DIR / "images/train").glob("*.*"))
    cal_cnt = 0
    for idx, p in enumerate(v3_tr):
        os.symlink(p, OUT_DIR / "images/train" / p.name)
        lbl = V3_DIR / "labels/train" / f"{p.stem}.txt"
        if lbl.exists():
            os.symlink(lbl, OUT_DIR / "labels/train" / lbl.name)
        if cal_cnt < 20 and idx % max(1, len(v3_tr) // 20) == 0:
            shutil.copy2(p, CALIB_DIR / f"calib_aerial_{cal_cnt:03d}{p.suffix}")
            cal_cnt += 1

    # 2) 3,500 kahverengi / ic-mekan / agac / havadan-zemin / cok-renkli siki-kutulu drone karesi
    saved_syn = 0
    for i in range(3650):
        if saved_syn >= 3500:
            break
        r = random.random()
        if lab_imgs and r < 0.28:
            bg = random_crop_lab(lab_imgs)
        elif nonsky_bgs and r < 0.60:
            bg = random.choice(nonsky_bgs).copy()
        else:
            bg = make_textured_color_bg()
        crop, alpha = random.choice(cutouts)
        img_out, box = composite_drone(bg, crop, alpha)
        if box is None:
            continue
        stem = f"v5_anybg_{saved_syn:05d}"
        ip = OUT_DIR / "images/train" / f"{stem}.jpg"
        cv2.imwrite(str(ip), img_out, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        (OUT_DIR / "labels/train" / f"{stem}.txt").write_text(
            f"0 {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}\n"
        )
        if cal_cnt < 40 and saved_syn % 170 == 0:
            shutil.copy2(ip, CALIB_DIR / f"calib_anybg_{cal_cnt:03d}.jpg")
            cal_cnt += 1
        saved_syn += 1

    # 3) 600 dronsuz zorlu negatif arka plan (oda, dolap, kahverengi fayans, orman, zemin)
    for i in range(600):
        if lab_imgs and i < 200:
            bg = random_crop_lab(lab_imgs)
        elif nonsky_bgs and i < 400:
            bg = random.choice(nonsky_bgs).copy()
        else:
            bg = make_textured_color_bg()
        stem = f"v5_neg_{i:04d}"
        cv2.imwrite(str(OUT_DIR / "images/train" / f"{stem}.jpg"), bg, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        (OUT_DIR / "labels/train" / f"{stem}.txt").write_text("")

    # 4) Dogrulama: TUM 804 gercek havadan val (symlink) + 300 kahverengi/dokulu val = 1,104 val
    v3_va = sorted((V3_DIR / "images/val").glob("*.*"))
    for p in v3_va:
        os.symlink(p, OUT_DIR / "images/val" / p.name)
        lbl = V3_DIR / "labels/val" / f"{p.stem}.txt"
        if lbl.exists():
            os.symlink(lbl, OUT_DIR / "labels/val" / lbl.name)
    val_syn = 0
    for i in range(320):
        if val_syn >= 300:
            break
        bg = random_crop_lab(lab_imgs) if (lab_imgs and i < 100) else make_textured_color_bg()
        crop, alpha = random.choice(cutouts)
        img_out, box = composite_drone(bg, crop, alpha)
        if box is None:
            continue
        stem = f"v5_val_anybg_{val_syn:04d}"
        cv2.imwrite(str(OUT_DIR / "images/val" / f"{stem}.jpg"), img_out, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        (OUT_DIR / "labels/val" / f"{stem}.txt").write_text(
            f"0 {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}\n"
        )
        val_syn += 1

    (OUT_DIR / "data.yaml").write_text(f"""# Master v5-10K Aerial + Multi-Background Drone Dataset
path: {OUT_DIR}
train: images/train
val: images/val

nc: 1
names:
  0: quadcopter
""")
    tot_tr = len(v3_tr) + saved_syn + 600
    tot_va = len(v3_va) + val_syn
    print(f"=== V5-10K DATASET READY === Train={tot_tr} (Real={len(v3_tr)} + Syn={saved_syn} + Neg=600) | Val={tot_va} | Total={tot_tr + tot_va} | Calib={cal_cnt}", flush=True)


if __name__ == "__main__":
    main()
