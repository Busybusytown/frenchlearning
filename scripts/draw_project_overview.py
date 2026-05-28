from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "项目概述图.png"
W, H = 1600, 1000

BLUE = "#15539d"
BLUE2 = "#2563ad"
GREEN = "#399447"
ORANGE = "#d98218"
PURPLE = "#7c4db3"
RED = "#d85a3a"
DARK = "#111827"
GRAY = "#475569"


def get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ]
    for path in candidates:
        if path and Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


img = Image.new("RGB", (W, H), "#f7fbff")
d = ImageDraw.Draw(img)

F_TITLE = get_font(42, True)
F_SUB = get_font(20, True)
F_PANEL = get_font(20, True)
F_H = get_font(16, True)
F_TXT = get_font(14)
F_SMALL = get_font(12)
F_NUM = get_font(22, True)
F_RESULT = get_font(19, True)


def text_center(x: float, y: float, text: str, font: ImageFont.FreeTypeFont, fill: str = DARK) -> None:
    box = d.textbbox((0, 0), text, font=font)
    d.text((x - (box[2] - box[0]) / 2, y - (box[3] - box[1]) / 2), text, font=font, fill=fill)


def rounded(xy, fill: str, outline: str = BLUE, width: int = 2, radius: int = 8) -> None:
    d.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def panel(x: int, y: int, w: int, h: int, title: str) -> None:
    rounded((x, y, x + w, y + h), "#ffffff", BLUE, 3, 8)
    d.rounded_rectangle((x, y, x + w, y + 38), radius=8, fill=BLUE)
    d.rectangle((x, y + 24, x + w, y + 38), fill=BLUE)
    text_center(x + w / 2, y + 20, title, F_PANEL, "white")


def box(x: int, y: int, w: int, h: int, title: str, lines=None, color: str = BLUE2, fill: str = "#f8fbff") -> None:
    rounded((x, y, x + w, y + h), fill, color, 2, 7)
    text_center(x + w / 2, y + 22, title, F_H)
    if lines:
        yy = y + 42
        for line in lines:
            d.text((x + 12, yy), line, font=F_SMALL, fill="#334155")
            yy += 18


def arrow(x1: int, y1: int, x2: int, y2: int, color: str = DARK, width: int = 2) -> None:
    d.line((x1, y1, x2, y2), fill=color, width=width)
    if abs(y2 - y1) >= abs(x2 - x1):
        step = 7 if y2 >= y1 else -7
        d.polygon([(x2, y2), (x2 - 5, y2 - step), (x2 + 5, y2 - step)], fill=color)
    else:
        step = 7 if x2 >= x1 else -7
        d.polygon([(x2, y2), (x2 - step, y2 - 5), (x2 - step, y2 + 5)], fill=color)


def numbered_step(x: int, y: int, n: int, title: str, desc: list[str]) -> None:
    d.rounded_rectangle((x, y, x + 32, y + 40), radius=7, fill=BLUE)
    text_center(x + 16, y + 22, str(n), F_NUM, "white")
    box(x + 44, y, 150, 40, title, None)
    yy = y + 4
    for line in desc:
        d.text((x + 214, yy), line, font=F_SMALL, fill=DARK)
        yy += 18


text_center(W / 2, 36, "法语朗读智能评分与错误诊断项目：模型架构与训练流程总览", F_TITLE)
text_center(W / 2, 74, "基于 wav2vec2 + 文本对齐 + 声学/节奏特征的多标签错误识别与三维评分回归", F_SUB, GRAY)

panel(16, 98, 420, 755, "A. 数据预处理与标注集构建")
panel(452, 98, 565, 755, "B. 特征体系与 Selective Fusion 主体模型")
panel(1034, 98, 550, 365, "C. 训练流程与评估策略")
panel(1034, 482, 550, 371, "D. 评分回归与结果输出配置")

# Panel A
x, y = 32, 154
steps = [
    ("原始朗读数据", ["wav 音频 + txt 文本", "法语朗读分段样本"]),
    ("ASR 推理结果", ["hypothesis / speaker_id", "text_id / score_source"]),
    ("均衡抽样", ["按质量分 5 桶抽样", "group1/group2 各 100 条"]),
    ("人工标注工具", ["FrenchAudioLabeler", "播放 / 勾选 / 保存 CSV"]),
    ("三维评分", ["accuracy / fluency_order", "smoothness，0-5 分"]),
    ("10 类错误标签", ["发音 / 联诵 / 漏读", "替换 / 长停顿 / 重复"]),
    ("训练数据集", ["training_dataset.csv", "200 条 / 54 位说话人"]),
    ("候选池补标", ["weak_label_candidate_pool", "1477 条弱标签候选"]),
]
for i, (title, desc) in enumerate(steps, 1):
    yy = y + (i - 1) * 72
    numbered_step(x, yy, i, title, desc)
    if i < len(steps):
        arrow(x + 118, yy + 44, x + 118, yy + 66, BLUE2)
rounded((40, 736, 404, 822), "#fbfdff", BLUE2, 2, 7)
d.text((56, 755), "脚本：build_balanced_samples.py / audio_labeler_desktop.py", font=F_SMALL, fill=DARK)
d.text((56, 778), "train_error_baselines.py / build_weak_label_candidate_pool.py", font=F_SMALL, fill=DARK)
d.text((56, 801), "目标：形成可训练、可复核、可扩充的监督数据集", font=F_SMALL, fill=DARK)

# Panel B
bx, by = 472, 154
box(bx, by, 155, 76, "音频波形", ["16k mono，最长 15s"], GREEN, "#f4fbf3")
d.line(
    [(bx + 20, by + 55), (bx + 38, by + 28), (bx + 58, by + 58), (bx + 78, by + 35), (bx + 98, by + 50), (bx + 122, by + 27), (bx + 140, by + 48)],
    fill=BLUE2,
    width=3,
)
box(bx + 205, by, 155, 76, "参考文本 + ASR", ["reference_text", "hypothesis_text"], ORANGE, "#fff8ee")
box(bx + 410, by, 115, 76, "标注结果", ["10 labels", "3 scores"], PURPLE, "#fbf7ff")
arrow(bx + 78, by + 82, bx + 78, by + 120)
box(bx, by + 122, 155, 78, "wav2vec2 Encoder", ["large-xlsr-53-french", "mean pooling"], BLUE2)
arrow(bx + 78, by + 205, bx + 78, by + 238)
box(bx, by + 240, 155, 54, "PCA 降维", ["EMB_DIM = 32"], BLUE2)
arrow(bx + 282, by + 82, bx + 282, by + 120)
box(bx + 190, by + 122, 185, 96, "文本对齐特征", ["SequenceMatcher 编辑路径", "delete / insert / replace", "tok_delete_ratio 等"], ORANGE, "#fff8ee")
arrow(bx + 468, by + 82, bx + 468, by + 120)
box(bx + 400, by + 122, 135, 96, "声学节奏特征", ["silence_ratio", "pause_density", "tempo_gap / repeat"], GREEN, "#f4fbf3")
arrow(bx + 78, by + 301, bx + 78, by + 340, BLUE2)
arrow(bx + 282, by + 225, bx + 235, by + 340, BLUE2)
arrow(bx + 468, by + 225, bx + 380, by + 340, BLUE2)
rounded((bx + 38, by + 340, bx + 493, by + 550), "#f8fbff", BLUE2, 2, 8)
text_center(bx + 265, by + 366, "Selective Fusion：按标签性质选择特征与模型", F_RESULT, "#0f3e7a")
box(bx + 64, by + 395, 130, 78, "发音类 6 标签", ["embedding + scalar", "Random Forest"], GREEN, "#f4fbf3")
box(bx + 208, by + 395, 130, 78, "内容类 2 标签", ["embedding + align", "Logistic Reg."], ORANGE, "#fff8ee")
box(bx + 352, by + 395, 118, 78, "流畅类 2 标签", ["embedding + tempo", "Logistic Reg."], PURPLE, "#fbf7ff")
box(bx + 182, by + 498, 166, 38, "逐标签阈值调优", None, BLUE2)
arrow(bx + 265, by + 556, bx + 265, by + 594)
box(bx + 105, by + 595, 320, 54, "输出：10 类错误标签 + 置信度", ["Macro-F1=0.6021，弱标签平均F1=0.4269"], RED, "#fff7f5")
rounded((bx + 12, by + 675, bx + 518, by + 717), "#fbfdff", BLUE2, 2, 7)
text_center(bx + 265, by + 697, "脚本：train_wav2vec_baseline.py / train_selective_fusion.py", F_SMALL)

# Panel C
cx, cy = 1058, 152
flow = ["读取训练集", "按说话人划分", "特征矩阵构建", "逐标签二分类", "弱标签过采样", "阈值搜索 + 评估"]
colors = [BLUE2, GREEN, ORANGE, BLUE2, PURPLE, GREEN]
fills = ["#f8fbff", "#f4fbf3", "#fff8ee", "#f8fbff", "#fbf7ff", "#f4fbf3"]
for i, name in enumerate(flow):
    yy = cy + i * 58
    box(cx, yy, 150, 32, name, None, colors[i], fills[i])
    if i < len(flow) - 1:
        arrow(cx + 75, yy + 34, cx + 75, yy + 55)
rounded((cx + 185, cy, cx + 503, cy + 155), "#fbfdff", BLUE2, 2, 7)
text_center(cx + 344, cy + 24, "实验数据与训练配置", F_H)
for j, line in enumerate(["• rows=200，train=144，test=56", "• speaker-level GroupShuffleSplit", "• wav2vec2 embedding + PCA(32)", "• RF: n_estimators=300, max_depth=8", "• LogReg: class_weight=balanced"]):
    d.text((cx + 205, cy + 48 + j * 23), line, font=F_SMALL, fill=DARK)
rounded((cx + 185, cy + 178, cx + 503, cy + 322), "#fbfdff", BLUE2, 2, 7)
text_center(cx + 344, cy + 202, "核心评估指标", F_H)
for j, line in enumerate(["• 多标签：Precision / Recall / F1", "• 总体：Macro-F1 / Micro-F1", "• 弱标签：omission / substitution", "  long_pause / repetition 平均 F1"]):
    d.text((cx + 205, cy + 226 + j * 24), line, font=F_SMALL, fill=DARK)

# Panel D
dx, dy = 1058, 538
sections = [
    ("Σ", "三维评分回归目标", ["accuracy_score / fluency_order_score / smoothness_score"], BLUE2, "#f8fbff"),
    ("f", "回归特征配置", ["wav2vec2 + WER/CER + 词重合 + 删除/替换比例", "静音率 / 停顿密度 / tempo_gap / 重复比例"], GREEN, "#f4fbf3"),
    ("M", "模型与指标", ["Ridge / ElasticNet / SVR-RBF / RF / ExtraTrees / HGB", "评估：MAE、RMSE、QWK；预测裁剪到 0-5"], ORANGE, "#fff8ee"),
]
for i, (icon, title, lines, color, fill) in enumerate(sections):
    yy = dy + i * 86
    rounded((dx, yy, dx + 502, yy + 72), fill, color, 2, 7)
    d.rounded_rectangle((dx + 14, yy + 15, dx + 56, yy + 57), radius=8, fill=color)
    text_center(dx + 35, yy + 37, icon, get_font(26, True), "white")
    d.text((dx + 80, yy + 16), title, font=F_H, fill=DARK)
    for j, line in enumerate(lines):
        d.text((dx + 80, yy + 40 + j * 18), line, font=F_SMALL, fill=DARK)
rounded((dx, dy + 260, dx + 502, dy + 314), "#fbf7ff", PURPLE, 2, 7)
d.text((dx + 24, dy + 278), "当前结论：评分任务更适合回归，不适合现阶段直接做 6 分类。", font=F_H, fill=DARK)
d.text((dx + 24, dy + 302), "最佳 MAE 约：accuracy 0.86，fluency 0.90，smoothness 0.87。", font=F_SMALL, fill=DARK)

# Bottom conclusion
rounded((16, 872, 1584, 968), "#ffffff", BLUE, 3, 8)
d.ellipse((40, 886, 108, 954), fill=BLUE)
d.text((64, 902), "!", font=get_font(36, True), fill="white")
d.text((126, 902), "核心结论：", font=F_RESULT, fill="#0f3e7a")
d.text((232, 902), "本项目形成“数据抽样与标注 → wav2vec2 深度表征 → 文本/声学/节奏特征融合 → 多标签错误识别 + 评分回归”的完整研究闭环。", font=F_H, fill=DARK)
d.text((126, 936), "当前最优错误识别方案为 Selective Fusion，适合优先作为法语朗读教学中的辅助诊断工具；漏读、替换、长停顿和重复仍需通过补标与细粒度时序建模继续提升。", font=F_TXT, fill=DARK)

img.save(OUT, quality=95)
print(OUT)
