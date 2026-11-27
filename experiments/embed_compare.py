#!/usr/bin/env python3
"""embed_compare.py — какая модель лучше отличает людей на ВАШЕЙ камере.

Берёт видео и detections_pre.csv (его пишет botreid_zones.py с --dump-emb), вырезает людей, считает эмбеддинги разными
моделями и меряет, насколько хорошо они разделяют:
  «один человек»  — две рамки одного трека (разные моменты, не перекрытые);
  «разные люди»   — две рамки в одном кадре с разными номерами.
Чем выше AUC и чем меньше пересечение — тем лучше модель для склейки. Эмбеддинги каждой модели сохраняются в <out>/emb_<модель>.npz.

Модели:  hsv (цвет одежды, без скачивания) | dinov2 | clip | onnx:путь/к/модели.onnx (любая re-id модель, вход 256x128, например OSNet)
Пример:
  python embed_compare.py --video cam.mp4 --det out/detections_pre.csv --out cmp --step 5 --models hsv,dinov2,clip
Нужно: opencv-python, numpy; для dinov2/clip ещё torch и transformers (pip install torch transformers).
"""
import argparse
import csv
import itertools
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def load_det(path, conf, min_area):
    by = defaultdict(list)
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["track_id"] in ("", "None", "nan") or r["label"] == "bus":
                continue
            b = [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
            if float(r["conf"]) < conf or (b[2] - b[0]) * (b[3] - b[1]) < min_area:
                continue
            by[int(r["frame"])].append((int(r["track_id"]), b))
    return by


def clean_boxes(items, W, H, occl, edge):
    out = []
    for tid, b in items:
        if b[0] <= edge or b[1] <= edge or b[2] >= W - edge or b[3] >= H - edge:
            continue
        ar = (b[2] - b[0]) * (b[3] - b[1])
        m = 0.0
        for t2, o in items:
            if t2 != tid:
                m = max(m, max(0, min(b[2], o[2]) - max(b[0], o[0])) * max(0, min(b[3], o[3]) - max(b[1], o[1])) / ar)
        if m < occl:
            out.append((tid, b))
    return out


def crop(img, b):
    x1, y1, x2, y2 = (int(round(v)) for v in b)
    return img[max(y1, 0):y2, max(x1, 0):x2]


# ---------------- модели: функция list[crop BGR] -> ndarray [n, d] ----------------
def m_hsv(crops):
    out = []
    for c in crops:
        c = cv2.resize(c, (64, 128))
        hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
        parts = []
        for a, b in ((0.10, 0.45), (0.50, 0.95)):          # верх и низ тела, без головы и ног
            p = hsv[int(a * 128):int(b * 128), 8:56]
            h = cv2.calcHist([p], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
            parts.append(np.sqrt(h / max(h.sum(), 1e-6)))
        out.append(np.concatenate(parts))
    return np.array(out, np.float32)


def _pad_square(c, size):
    h, w = c.shape[:2]
    s = max(h, w)
    canvas = np.full((s, s, 3), 114, np.uint8)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = c
    return cv2.resize(canvas, (size, size))


def make_dinov2(name="facebook/dinov2-base"):
    import torch
    from transformers import AutoModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(name).to(dev).eval()
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)

    def f(crops):
        out = []
        for i in range(0, len(crops), 32):
            x = np.stack([(cv2.cvtColor(cv2.resize(c, (112, 224)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - mean) / std
                          for c in crops[i:i + 32]]).transpose(0, 3, 1, 2)
            with torch.no_grad():
                h = model(pixel_values=torch.from_numpy(x).to(dev)).last_hidden_state
            out.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).cpu().numpy())
        return np.concatenate(out)
    return f


def make_clip(name="openai/clip-vit-base-patch16"):
    import torch
    from transformers import CLIPModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(name).to(dev).eval()
    mean = np.array([0.4815, 0.4578, 0.4082], np.float32)
    std = np.array([0.2686, 0.2613, 0.2758], np.float32)

    def f(crops):
        out = []
        for i in range(0, len(crops), 32):
            x = np.stack([(cv2.cvtColor(_pad_square(c, 224), cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - mean) / std
                          for c in crops[i:i + 32]]).transpose(0, 3, 1, 2)
            with torch.no_grad():
                o = model.get_image_features(pixel_values=torch.from_numpy(x).to(dev))
                if not torch.is_tensor(o):                      # новые версии transformers возвращают объект, не тензор
                    o = getattr(o, "image_embeds", None)
                    if o is None:
                        h = model.vision_model(pixel_values=torch.from_numpy(x).to(dev))
                        o = model.visual_projection(h.pooler_output)
                out.append(o.cpu().numpy())
        return np.concatenate(out)
    return f


def make_onnx(path):
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    shp = sess.get_inputs()[0].shape
    H, W = (shp[2], shp[3]) if isinstance(shp[2], int) and isinstance(shp[3], int) else (256, 128)
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)

    def f(crops):
        out = []
        for i in range(0, len(crops), 32):
            x = np.stack([(cv2.cvtColor(cv2.resize(c, (W, H)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - mean) / std
                          for c in crops[i:i + 32]]).transpose(0, 3, 1, 2)
            out.append(sess.run(None, {name: x.astype(np.float32)})[0].reshape(len(x), -1))
        return np.concatenate(out)
    return f


def get_model(spec):
    if spec == "hsv":
        return m_hsv
    if spec == "dinov2":
        return make_dinov2()
    if spec.startswith("dinov2:"):
        return make_dinov2(spec[7:])                          # например dinov2:facebook/dinov2-large
    if spec == "clip":
        return make_clip()
    if spec.startswith("onnx:"):
        return make_onnx(spec[5:])
    raise SystemExit(f"неизвестная модель {spec}")


def evaluate(E, tid, frm, rng):
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
    E = E - 0  # косинус по сырым признакам; ниже вариант с вычитанием среднего (убирает общий фон сцены)
    res = {}
    for tag, X in (("cos", E), ("cos-центр.", (E - E.mean(0)) / np.maximum(np.linalg.norm(E - E.mean(0), axis=1, keepdims=True), 1e-9))):
        byf, byt = defaultdict(list), defaultdict(list)
        for i, (t, f) in enumerate(zip(tid, frm)):
            byf[f].append(i)
            byt[t].append(i)
        diff = [float(X[i] @ X[j]) for ix in byf.values() for i, j in itertools.combinations(ix, 2) if tid[i] != tid[j]]
        same = []
        for ix in byt.values():
            for i, j in itertools.combinations(ix, 2):
                if abs(frm[i] - frm[j]) >= 3:
                    same.append(float(X[i] @ X[j]))
        if len(same) > 20000:
            same = list(rng.choice(same, 20000, replace=False))
        if len(diff) < 20 or len(same) < 20:
            res[tag] = None
            continue
        s, d = np.array(same), np.array(diff)
        sd = rng.choice(s, 30000), rng.choice(d, 30000)
        auc = float((sd[0] > sd[1]).mean() + 0.5 * (sd[0] == sd[1]).mean())
        thr = np.percentile(d, 95)                                   # допускаем 5% ложных склеек
        res[tag] = dict(auc=auc, same=s.mean(), diff=d.mean(), tpr=float((s > thr).mean()), n_same=len(s), n_diff=len(d))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--det", required=True, help="detections_pre.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=int, default=5, help="сколько кадров исходного видео на один кадр в detections_pre (stride)")
    ap.add_argument("--models", default="hsv,dinov2,clip,hsv+dinov2,hsv+clip,hsv+dinov2+clip")
    ap.add_argument("--frames", type=int, default=250, help="сколько кадров взять (равномерно по видео)")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--min-area", type=float, default=4000)
    ap.add_argument("--occl", type=float, default=0.15, help="не брать рамки, перекрытые другой больше этой доли")
    ap.add_argument("--edge", type=float, default=15)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    by = load_det(a.det, a.conf, a.min_area)
    cand = [f for f in sorted(by) if len(clean_boxes(by[f], W, H, a.occl, a.edge)) >= 1]
    sel = cand if len(cand) <= a.frames else [cand[int(i)] for i in np.linspace(0, len(cand) - 1, a.frames)]
    crops, tid, frm = [], [], []
    for f in sel:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f * a.step)
        ok, img = cap.read()
        if not ok:
            continue
        for t, b in clean_boxes(by[f], W, H, a.occl, a.edge):
            c = crop(img, b)
            if c.size:
                crops.append(c)
                tid.append(t)
                frm.append(f)
    print(f"кадров {len(sel)}, вырезано людей {len(crops)}, треков {len(set(tid))}")
    tid, frm = np.array(tid), np.array(frm)
    rng = np.random.default_rng(0)
    print(f"\n{'модель':<22}{'метрика':<12}{'AUC':>7}{'один':>8}{'разные':>8}{'TPR@5%':>9}")
    specs = [m.strip() for m in a.models.split(",") if m.strip()]
    base_specs = list(dict.fromkeys(b for sp in specs for b in sp.split("+")))
    cache = {}
    for b in base_specs:                                      # каждую базовую модель считаем один раз
        try:
            e = get_model(b)(crops)
            cache[b] = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
        except Exception as ex:  # noqa: BLE001
            print(f"{b}: не запустилось ({type(ex).__name__}: {ex})")
    for spec in specs:
        parts = spec.split("+")                               # «hsv+dinov2»: конкатенация нормированных векторов (косинус = среднее косинусов)
        if any(p_ not in cache for p_ in parts):
            continue
        E = np.concatenate([cache[p_] for p_ in parts], 1)
        np.savez_compressed(out / f"emb_{spec.replace(':', '_').replace('/', '_')[-40:]}.npz", tid=tid, frame=frm, vec=E.astype(np.float16))
        for tag, r in evaluate(E, tid, frm, rng).items():
            if r is None:
                print(f"{spec:<22}{tag:<12} мало пар")
            else:
                print(f"{spec[-21:]:<22}{tag:<12}{r['auc']:>7.3f}{r['same']:>8.2f}{r['diff']:>8.2f}{r['tpr']:>9.2f}")
    print("\nAUC: вероятность, что пара «один человек» похожа сильнее пары «разные люди» (0,5 — случайно, 1 — идеально).")
    print("TPR@5%: доля верно склеенных пар при 5% ложных склеек. Берите модель с лучшим AUC и TPR.")


if __name__ == "__main__":
    main()
