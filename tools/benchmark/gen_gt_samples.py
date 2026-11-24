# -*- coding: utf-8 -*-
"""生成带**真值 GT**的 benchmark 样本集（消除自证循环）。

与 gen_synth.py 的关键区别：
  - gen_synth 的文字是黑条（无法 OCR），本生成器用 PIL + 系统字体渲染真实文字，
    因此可计算端到端 OCR 字符错误率（CER）；
  - GT 四边形直接取自透视变换的目标四角 dst（渲染时精确已知），**不经过任何检测器**，
    是真正的真值，彻底摆脱 real_labels.json 的自证问题。

场景覆盖（报告 3.2 的五类 + 基准/曲面共 7 类）：
  clean / complex_bg / tilted / uneven_light / reflection / low_quality / curved

输出：tools/benchmark/gt_samples/
  images/<id>.jpg          渲染图
  gt_samples_manifest.json 样本清单（quad256 真值 + gt_text + 场景标签 + sha256）

GT 口径：quad256 = 渲染目标四角缩放到 256 空间；与 run_benchmark 一致。

用法：python tools/benchmark/gen_gt_samples.py [--count-per-scene 5] [--seed 2026]
"""
import argparse
import hashlib
import io
import json
import os
import sys

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(PROJ, "tools", "train"))
import gen_synth as gs

OUT = os.path.join(HERE, "gt_samples")
IMGDIR = os.path.join(OUT, "images")
MANIFEST = os.path.join(OUT, "gt_samples_manifest.json")

RENDER = 768          # 场景渲染边长（与 gen_synth 一致）
FONT_CN = "C:/Windows/Fonts/simsun.ttc"
FONT_EN = "C:/Windows/Fonts/arial.ttf"

# 真实印刷文本段落（自有编写，无版权素材）。每段作为一张文档的主体内容。
PARAGRAPHS = [
    "文档扫描识别技术通过图像处理算法自动检测纸张边界并矫正透视变形",
    "增值税专用发票购买方名称纳税人识别号地址电话开户行及账号如下",
    "本报告由国家语言文字工作委员会审定适用于现代汉语规范语法研究",
    "会议纪要出席人员缺席人员列席人员主持人记录人及主要议题如下所述",
    "产品说明书请在使用前仔细阅读本手册并妥善保管以备日后查阅参考",
    "合同甲乙双方本着平等自愿诚实信用的原则经友好协商达成如下协议",
    "实验数据记录表样品编号测量日期环境条件检测结果及备注信息如下",
    "Invoice date number description quantity unit price and total amount",
    "The quick brown fox jumps over the lazy dog near the river bank",
    "付款申请单申请部门申请人申请日期收款单位金额大写金额小写用途",
]

SCENES = ["clean", "complex_bg", "tilted", "uneven_light",
          "reflection", "low_quality", "curved"]
SCENE_LABEL = {
    "clean": "正拍文字页(基准)",
    "complex_bg": "复杂背景(花纹/杂物)",
    "tilted": "倾斜拍摄(±30°/横躺)",
    "uneven_light": "光照不均(暗角/半阴影)",
    "reflection": "阴影反光(塑封高光)",
    "low_quality": "低清晰度(远拍/强压缩)",
    "curved": "曲面(书页锅底变形)",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def make_text_document(rng, paragraphs):
    """渲染一张带真实文字的文档，返回 (doc_uint8, doc_corners, gt_text)。

    四角在文档自身坐标系，透视后由 random_perspective 给出目标角点 = 真值。
    """
    pw = int(rng.uniform(0.62, 0.92) * RENDER)
    ph = int(rng.uniform(0.66, 0.94) * RENDER)
    paper = int(rng.uniform(240, 252))
    # 纸面轻微纹理
    base = np.full((ph, pw), paper, np.float32)
    base += (gs.fractal_noise(ph, pw, rng, 3) - 127.5) * 0.04
    base = np.clip(base, 0, 255).astype(np.uint8)
    pil = Image.fromarray(cv2.cvtColor(base, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)

    # 字号：必须保证透视+重采样后字高 >=18px（416 输出），否则 OCR 识不出，
    # CER 会被字号运气混淆而非反映场景扰动。这里取较大的字号/行距。
    font_size = int(rng.uniform(0.045, 0.058) * ph)
    font_size = max(24, font_size)
    fcn = ImageFont.truetype(FONT_CN, font_size)
    fcn_small = ImageFont.truetype(FONT_CN, font_size)
    fen = ImageFont.truetype(FONT_EN, font_size)
    margin = int(pw * rng.uniform(0.07, 0.12))
    x0 = margin
    y = int(ph * 0.08)
    line_gap = int(font_size * rng.uniform(1.5, 2.0))
    max_x = pw - margin
    ink = int(rng.uniform(20, 55))
    gt_lines = []

    # 标题行
    title = rng.choice(paragraphs)[:12]
    draw.text((x0, y), title, fill=(ink, ink, ink), font=fcn)
    gt_lines.append(title)
    y += int(line_gap * 1.3)

    while y + font_size < ph - int(ph * 0.07):
        text = rng.choice(paragraphs)
        # 按宽度折行
        cur = ""
        for ch in text:
            trial = cur + ch
            bbox = fcn_small.getbbox(trial) if cur else fcn_small.getbbox(ch)
            wcur = bbox[2] - bbox[0] if bbox else 0
            if wcur > (max_x - x0) and cur:
                draw.text((x0, y), cur, fill=(ink, ink, ink), font=fcn_small)
                gt_lines.append(cur)
                y += line_gap
                cur = ch
            else:
                cur = trial
        if cur and y + font_size < ph - int(ph * 0.07):
            draw.text((x0, y), cur, fill=(ink, ink, ink), font=fcn_small)
            gt_lines.append(cur)
            y += line_gap

    doc_rgb = np.array(pil)
    doc = cv2.cvtColor(doc_rgb, cv2.COLOR_RGB2BGR)
    corners = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], np.float32)
    gt_text = "".join(gt_lines)
    return doc, corners, gt_text


def apply_scene_light(doc, scene, rng):
    """在文档自身坐标系施加场景特定的光照/反光/曲面变形。"""
    h, w = doc.shape[:2]
    f = doc.astype(np.float32)
    if scene == "uneven_light":
        # 强线性渐变 + 一侧暗角
        xx, yy = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
        grad = rng.uniform(35, 75)
        f += ((grad * xx * rng.choice([-1, 1])).astype(np.float32))[..., None]
        cy = rng.uniform(0.0, 1.0)
        f -= (rng.uniform(40, 90) * np.exp(-(((xx - cy) / 0.5) ** 2 + (yy / 1.2) ** 2)))[..., None]
    elif scene == "reflection":
        # 塑封高光：局部加性饱和亮斑（信息丢失型，正是本 App 弱项场景）
        xx, yy = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
        cx, cy = rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4)
        sigma = rng.uniform(0.16, 0.30)
        hi = np.exp(-(((xx - cx) / sigma) ** 2 + ((yy - cy) / (sigma * 1.4)) ** 2))
        f = f * (1 - hi[..., None] * 0.25) + 255 * (hi[..., None] * 0.95)
    elif scene == "curved":
        # 书页锅底弯曲：列方向 sin 位移，中间下凹（四角不动，GT 仍精确）
        amp = int(rng.uniform(0.02, 0.055) * h)
        if amp > 0:
            shifted = np.zeros_like(f)
            for x in range(w):
                dy = int(amp * np.sin(np.pi * x / (w - 1)))
                shifted[:, x] = np.roll(f[:, x], dy, axis=0)
            f = shifted
    return np.clip(f, 0, 255).astype(np.uint8)


def apply_camera_augment(img, scene, rng):
    """相机端增广：按场景强度施加噪声/模糊/JPEG。"""
    f = img.astype(np.float32)
    if scene == "low_quality":
        k = int(rng.choice([5, 7, 9]))
        f = cv2.GaussianBlur(f, (k, k), 0)
        f += rng.normal(0, rng.uniform(6, 14), f.shape)
    elif scene == "complex_bg":
        f += rng.normal(0, rng.uniform(3, 8), f.shape)
    else:
        f += rng.normal(0, rng.uniform(1, 4), f.shape)
    f = np.clip(f, 0, 255).astype(np.uint8)
    q = {"low_quality": (25, 45), "reflection": (55, 80)}.get(scene, (70, 95))
    ok, enc = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(*q))])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else f


def render_one(scene, rng, paragraphs):
    bg = gs.make_background(rng)
    if scene == "complex_bg":
        bg = gs.paste_distractors(bg, rng)
    doc, corners, gt_text = make_text_document(rng, paragraphs)
    doc = apply_scene_light(doc, scene, rng)

    # 透视：tilted 场景用更大倾角；其余用默认随机
    H, W = bg.shape[:2]
    cx = rng.uniform(0.34, 0.66) * W
    cy = rng.uniform(0.34, 0.66) * H
    scale = rng.uniform(0.62, 0.90) * min(W, H)
    if scene == "tilted":
        ang = rng.choice([-1, 1]) * rng.uniform(18, 32) * np.pi / 180
    else:
        ang = rng.uniform(-0.18, 0.18)
    ca, sa = np.cos(ang), np.sin(ang)
    w2 = rng.uniform(0.78, 1.0) * scale / 2
    h2 = rng.uniform(0.78, 1.0) * scale / 2
    base = np.array([[-w2, -h2], [w2, -h2], [w2, h2], [-w2, h2]], np.float32)
    jitter = rng.uniform(-0.05, 0.05, (4, 2))
    dst = base + jitter
    dst = dst @ np.array([[ca, sa], [-sa, ca]], np.float32).T + np.array([cx, cy], np.float32)

    M = cv2.getPerspectiveTransform(corners, dst.astype(np.float32))
    warped = cv2.warpPerspective(doc, M, (W, H), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [np.round(dst).astype(np.int32)], 255)
    m3 = cv2.merge([mask, mask, mask]).astype(np.float32) / 255.0
    img = np.clip(warped * m3 + bg * (1 - m3), 0, 255).astype(np.uint8)
    img = apply_camera_augment(img, scene, rng)

    # 超采样缩到接近真实相机重采样尺寸（416），GT 同步缩放
    SZ = 416
    img = cv2.resize(img, (SZ, SZ), interpolation=cv2.INTER_AREA)
    f = SZ / float(W)
    quad416 = dst * f
    quad256 = quad416 * (256.0 / SZ)
    return img, quad256, gt_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count-per-scene", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    os.makedirs(IMGDIR, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    gs.REAL_POOL = gs.load_real_photos(os.path.join(PROJ, "tools"))
    print("真实背景补丁:", len(gs.REAL_POOL), "张")

    samples = []
    for scene in SCENES:
        for k in range(args.count_per_scene):
            img, quad256, gt_text = render_one(scene, rng, PARAGRAPHS)
            sid = "gt_%s_%02d" % (scene, k)
            path = os.path.join(IMGDIR, sid + ".jpg")
            cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            samples.append({
                "id": sid,
                "file": "gt_samples/images/" + sid + ".jpg",
                "path_rel": os.path.join("tools", "benchmark", "gt_samples", "images", sid + ".jpg"),
                "scene": SCENE_LABEL[scene],
                "category": scene,
                "sha256": sha256(path),
                "quad256": np.round(quad256, 2).tolist(),
                "gt_text": gt_text,
                "gt_source": "render_truth (perspective dst corners, no detector)",
            })
        print("  %-14s %d 张" % (scene, args.count_per_scene))

    manifest = {
        "schema": 1,
        "benchmark_id": "qss-doc-scan-GT-v1",
        "gt_source": "render_truth",
        "gt_note": "四边形取自透视变换目标角点 dst（渲染真值），不经过任何检测器。"
                   "gt_text 为渲染所用文本，供 OCR CER 计算。",
        "render_size": 416,
        "gt_space": 256,
        "scenes": SCENE_LABEL,
        "n_samples": len(samples),
        "seed": args.seed,
        "samples": samples,
    }
    with io.open(MANIFEST, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("完成: %d 张 -> %s" % (len(samples), MANIFEST))

    # 拼图预览（每场景首张），按 4 列排，末行补白块对齐
    tiles = []
    for scene in SCENES:
        s = next(x for x in samples if x["category"] == scene)
        im = cv2.imread(os.path.join(PROJ, s["path_rel"]))
        q = np.asarray(s["quad256"], float) * (416.0 / 256.0)
        cv2.polylines(im, [np.round(q).astype(np.int32)], True, (0, 0, 255), 2)
        cv2.putText(im, scene, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        tiles.append(cv2.resize(im, (300, 300)))
    while len(tiles) % 4 != 0:
        tiles.append(np.full((300, 300, 3), 255, np.uint8))
    grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(os.path.join(OUT, "preview.jpg"), grid)
    print("预览:", os.path.join(OUT, "preview.jpg"))


if __name__ == "__main__":
    main()
