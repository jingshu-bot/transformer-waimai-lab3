"""Generate a Chinese architecture diagram for the selected M configuration."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUTPUT = Path("figures")


def main():
    OUTPUT.mkdir(exist_ok=True)
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    font = FontProperties(fname=str(font_path))
    plt.rcParams["font.family"] = font.get_name()
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["svg.fonttype"] = "path"
    fig, ax = plt.subplots(figsize=(16, 12))
    fig.patch.set_facecolor("white")
    ax.set(xlim=(0, 16), ylim=(0, 12.7))
    ax.axis("off")
    dark, muted = "#172B3A", "#4D6170"
    gray_fill, gray_edge = "#F1F5F8", "#9AADBB"
    blue_fill, blue_edge = "#EAF2FB", "#487FB3"
    green_fill, green_edge = "#E9F6EF", "#2B855C"
    orange_fill, orange_edge = "#FFF3DF", "#BD7920"

    def text(x, y, value, size=14, color=dark, weight="normal", ha="center", va="center"):
        ax.text(x, y, value, fontsize=size, color=color, fontproperties=font,
                fontweight=weight, ha=ha, va=va, linespacing=1.5)

    def box(x, y, width, height, title, subtitle="", fill=gray_fill, edge=gray_edge):
        ax.add_patch(FancyBboxPatch((x, y), width, height,
                                  boxstyle="round,pad=0.02,rounding_size=0.10",
                                  facecolor=fill, edgecolor=edge, linewidth=1.5))
        if subtitle:
            text(x + width / 2, y + height * 0.68, title, size=15, weight="bold")
            text(x + width / 2, y + height * 0.28, subtitle, size=12, color=muted)
        else:
            text(x + width / 2, y + height / 2, title, size=15)

    def arrow(start, end, color=muted):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>",
                                    mutation_scale=15, color=color, linewidth=1.6,
                                    shrinkA=2, shrinkB=3))

    text(8, 12.25, "完整 Transformer 的两项改进", size=24, weight="bold")
    text(8, 11.72, "共同输入：评论分词与编号，截断或填充至 40 词元", size=14, color=muted)
    text(4.1, 11.10, "原模型 A", size=18, weight="bold")
    text(11.9, 11.10, "改进模型 M", size=18, color=green_edge, weight="bold")
    left_x, right_x, width = 0.8, 8.6, 6.6
    ys = [9.75, 8.35, 6.95, 5.55]
    height = 0.92
    box(left_x, ys[0], width, height, "词嵌入 ＋ 正弦位置编码",
        r"$x_i = \sqrt{128}\,E(w_i) + PE(i)$", fill=blue_fill, edge=blue_edge)
    box(right_x, ys[0], width, height, "改进 ① 位置编码幅度缩放",
        r"$x_i = \sqrt{128}\,E(w_i) + 0.1\,PE(i)$", fill=orange_fill, edge=orange_edge)
    for x in [left_x, right_x]:
        box(x, ys[1], width, height, "完整 Transformer 编码器 × 2",
            "4 头自注意力、前馈网络、残差、LayerNorm", fill=blue_fill, edge=blue_edge)
    box(left_x, ys[2], width, height, "忽略 PAD 的均值池化",
        "所有真实词元权重相同：1 / 有效词元数")
    box(right_x, ys[2], width, height, "改进 ② 可学习注意力池化",
        "为各词元学习权重，再加权汇总", fill=green_fill, edge=green_edge)
    for x in [left_x, right_x]:
        box(x, ys[3], width, height, "Dropout ＋ 线性分类层",
            "128 维句向量 → 2 个 logits → 类别")
        for top, bottom in zip(ys[:-1], ys[1:]):
            arrow((x + width / 2, top), (x + width / 2, bottom + height))
    text(11.9, 5.10, "0.1 为固定超参数；编码器的必要模块全部保留", size=12, color=muted)

    ax.plot([0.8, 15.2], [4.72, 4.72], color="#D9E2E8", linewidth=1)
    text(0.8, 4.24, "注意力池化内部原理", size=18, weight="bold", ha="left")
    text(15.2, 4.24, "B：批大小　L：序列长度　D = 128", size=12, color=muted, ha="right")
    y, h = 2.50, 1.35
    items = [
        (0.8, 2.65, "编码器输出 H", "各词元上下文向量 $h_i$\n[B, L, 128]", blue_fill, blue_edge),
        (4.0, 2.65, "线性打分", "$e_i = w^T h_i$\n[B, L]", green_fill, green_edge),
        (7.2, 3.25, "PAD 遮罩 ＋ Softmax", "PAD 得分设为 $-\\infty$\n归一化得到权重 $\\beta_i$", green_fill, green_edge),
        (11.0, 4.2, "加权求和", "$z = \\sum_i \\beta_i h_i$\n句向量 z：[B, 128]", green_fill, green_edge),
    ]
    for x, w, title, subtitle, fill, edge in items:
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                  boxstyle="round,pad=0.02,rounding_size=0.10",
                                  facecolor=fill, edgecolor=edge, linewidth=1.5))
        text(x + w / 2, y + 1.06, title, size=14, weight="bold")
        text(x + w / 2, y + 0.45, subtitle, size=12, color=muted)
    for first, second in zip(items[:-1], items[1:]):
        arrow((first[0] + first[1], y + h / 2), (second[0], y + h / 2))
    arrow((2.1, y), (2.1, 2.20))
    ax.plot([2.1, 13.1], [2.20, 2.20], color=muted, linewidth=1.4)
    arrow((13.1, 2.20), (13.1, y))
    text(7.4, 1.98, "加权求和同时使用原始上下文向量 $h_i$", size=12, color=muted)
    text(0.8, 1.35, "权重规则：PAD 的 $\\beta_i = 0$；真实词元权重之和为 1。", size=13, ha="left")
    text(0.8, 0.85, "初始化：打分向量 w = 0，因此从均匀池化开始；训练后由分类损失学习词元权重。", size=13, ha="left")
    text(0.8, 0.35, "新增参数：w ∈ R¹²⁸，共 128 个；图中权重为符号表达，不代表实测词语重要性。",
         size=12, color=muted, ha="left")
    fig.subplots_adjust(left=0.015, right=0.985, top=0.985, bottom=0.015)
    for suffix in ["png", "svg"]:
        fig.savefig(OUTPUT / f"改进模块原理图.{suffix}", dpi=180, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(str((OUTPUT / "改进模块原理图.png").resolve()))
    print(str((OUTPUT / "改进模块原理图.svg").resolve()))


if __name__ == "__main__":
    main()
