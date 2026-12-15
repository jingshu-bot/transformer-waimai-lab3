"""Generate comparisons from saved validation predictions and epoch logs."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_experiments import metrics


NAMES = {
    "A": "完整模型", "B": "Adam 优化器", "C": "关闭 Dropout", "D": "关闭权重衰减",
    "E": "去掉位置编码", "F": "单头注意力", "G": "去掉残差连接", "H": "去掉层归一化",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    args = parser.parse_args()
    output = args.results
    results = {}
    histories = {}
    for group in "ABCDEFGH":
        result = json.loads((output / group / "metrics.json").read_text(encoding="utf-8"))
        history = json.loads((output / group / "history.json").read_text(encoding="utf-8"))
        with np.load(output / group / "val_predictions.npz") as saved:
            recomputed = metrics(saved["y_true"], saved["y_pred"])
        for key in ["accuracy", "precision", "recall", "f1", "macro_f1"]:
            assert abs(recomputed[key] - result["validation"][key]) < 1e-12, (group, key)
        assert len(history) == result["config"]["epochs"] == result["epochs_completed"]
        assert [item["epoch"] for item in history] == list(range(1, len(history) + 1))
        expected_best = max(history, key=lambda r: (r["val_macro_f1"], -r["val_loss"]))
        assert expected_best["epoch"] == result["best_epoch"]
        assert not result["test_evaluated"]
        assert (output / group / "best.pt").stat().st_size > 0
        results[group] = result
        histories[group] = history
    assert len({r["initial_common_parameter_sha256"] for r in results.values()}) == 1
    assert len({r["data_fingerprint"] for r in results.values()}) == 1
    rows = []
    baseline_f1 = results["A"]["validation"]["macro_f1"]
    for group, result in results.items():
        score = result["validation"]
        rows.append({
            "group": group, "name": NAMES[group], "best_epoch": result["best_epoch"],
            **{key: score[key] for key in ["accuracy", "precision", "recall", "f1",
                                           "macro_precision", "macro_recall", "macro_f1", "loss"]},
            "delta_macro_f1_percentage_points": 100 * (score["macro_f1"] - baseline_f1),
            "parameters": result["parameter_count"], "training_seconds": result["training_seconds"],
            "peak_gpu_allocated_mb": result["peak_gpu_allocated_mb"],
        })
    comparison = pd.DataFrame(rows)
    comparison.to_csv(output / "comparison.csv", index=False, encoding="utf-8-sig")
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.2})
    for metric, filename, ylabel in [
        ("val_loss", "validation_loss.png", "Validation cross-entropy loss"),
        ("train_loss", "training_loss.png", "Training cross-entropy loss"),
        ("val_macro_f1", "validation_macro_f1.png", "Validation Macro-F1"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 5.5))
        for group, history in histories.items():
            ax.plot([r["epoch"] for r in history], [r[metric] for r in history],
                    label=f"{group}: {results[group]['config']['name']}", linewidth=1.6)
        ax.set(xlabel="Epoch", ylabel=ylabel, xticks=range(1, 21, 2))
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(output / filename, dpi=180)
        plt.close(fig)
    for groups, filename, title in [
        ("BCD", "optimization_regularization_loss.png", "Optimization and regularization"),
        ("EFGH", "ablation_loss.png", "Encoder component ablations"),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for ax, group in zip(axes.flat, groups):
            for key in ["A", group]:
                history = histories[key]
                ax.plot([r["epoch"] for r in history], [r["val_loss"] for r in history],
                        label=f"{key}: {results[key]['config']['name']}")
            ax.set(xlabel="Epoch", ylabel="Validation CE loss", xticks=[1, 5, 10, 15, 20])
            ax.legend(fontsize=8)
        if len(groups) == 3:
            ax = axes.flat[-1]
            for metric, label in [("train_loss", "Training"), ("val_loss", "Validation")]:
                ax.plot([r["epoch"] for r in histories["A"]],
                        [r[metric] for r in histories["A"]], label=label)
            ax.set(title="A: full model", xlabel="Epoch", ylabel="CE loss", xticks=[1, 5, 10, 15, 20])
            ax.legend()
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(output / filename, dpi=180)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5))
    positions = np.arange(8)
    width = 0.19
    for index, (key, label) in enumerate([
        ("accuracy", "Accuracy"), ("precision", "Precision (positive)"),
        ("recall", "Recall (positive)"), ("macro_f1", "Macro-F1"),
    ]):
        ax.bar(positions + (index - 1.5) * width, comparison[key], width, label=label)
    ax.set(xticks=positions, xticklabels=list("ABCDEFGH"), xlabel="Experiment group",
           ylabel="Validation score", ylim=(0, 1))
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(output / "validation_metrics.png", dpi=180)
    plt.close(fig)
    selected = max(results, key=lambda g: (
        results[g]["validation"]["macro_f1"], -results[g]["validation"]["loss"]
    ))
    best = results[selected]
    env = json.loads((output / "environment.json").read_text(encoding="utf-8"))
    data = json.loads((args.prepared / "data_summary.json").read_text(encoding="utf-8"))
    lines = [
        "# 实验三八组实验结果", "",
        f"八组各完成 20 轮训练。按验证集 Macro-F1 选模，最高为 {selected} 组（{NAMES[selected]}），"
        f"最佳轮次 {best['best_epoch']}，Macro-F1 为 {best['validation']['macro_f1']:.4%}。",
        "本次对比只使用验证集，尚未评估测试集。", "",
        "## 数据与设置", "",
        f"原始数据 {data['source_rows']} 条，删除 {data['conflicting_texts']} 组标签冲突文本的 "
        f"{data['conflicting_rows_removed']} 条记录，保留 {data['clean_rows']} 条。",
        "训练、验证、测试数量分别为 " + "、".join(
            str(data["splits"][name]["count"]) for name in ["train", "val", "test"]
        ) + "。固定种子 42，按类别分层随机划分，三部分无相同评论交叉。",
        f"jieba 分词，HMM=False，不去停用词；词表仅由训练集构建，最小词频 2，"
        f"词表大小 {data['vocab_size']}（含 PAD 和 UNK），序列长度 40。",
        "公共参数：batch size 128，学习率 0.001，20 轮，编码器 2 层，"
        "d_model=128，d_ff=256，梯度裁剪范数 1.0。完整模型为 4 头、正弦位置编码、"
        "后置 LayerNorm、残差连接、忽略 PAD 的均值池化。",
        "A 组使用 AdamW、Dropout=0.2、weight_decay=0.01；其余组只改变预先指定因素。"
        "B 组 Adam 的 weight_decay 同为 0.01，其 L2 正则化与 AdamW 的解耦衰减机制不同。",
        "各组共享初始公共参数、数据划分及每轮样本顺序，使用 FP32，开启确定性算法。"
        "所有组均训练完整 20 轮，再恢复验证集 Macro-F1 最高的权重，平分时选验证损失更低的轮次。",
        f"设备：{env['gpu']}；PyTorch {env['packages']['torch']}；Python {env['python']}。", "",
        "## 验证集结果", "",
        "Precision、Recall、F1 以 label=1 为正类；Macro-F1 为两个类别 F1 的算术平均。"
        "表中均为各组自身最佳轮次的验证结果，差值单位为百分点。", "",
        "| 组别 | 配置 | 最佳轮次 | Accuracy | Precision | Recall | F1 | Macro-F1 | 相对 A 差值 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(f"| {row['group']} | {row['name']} | {row['best_epoch']} | "
                     + " | ".join(f"{row[key]:.2%}" for key in
                                  ["accuracy", "precision", "recall", "f1", "macro_f1"])
                     + f" | {row['delta_macro_f1_percentage_points']:+.2f} |")
    lines += ["", "## 对比观察", ""]
    for group in "BCDEFGH":
        delta = results[group]["validation"]["macro_f1"] - baseline_f1
        direction = "提高" if delta > 0 else "降低" if delta < 0 else "持平，变化为"
        lines.append(f"- {group} 组（{NAMES[group]}）相对 A 组的验证 Macro-F1 {direction} "
                     f"{abs(delta) * 100:.2f} 个百分点。")
    early_best_count = sum(result["best_epoch"] <= 2 for result in results.values())
    first_a, last_a = histories["A"][0], histories["A"][-1]
    lines += [
        "",
        f"八组中有 {early_best_count} 组在第 1 或第 2 轮取得最高验证 Macro-F1。"
        f"A 组训练损失从 {first_a['train_loss']:.4f} 降至 {last_a['train_loss']:.4f}，"
        f"验证损失却从 {first_a['val_loss']:.4f} 升至 {last_a['val_loss']:.4f}，"
        "表现出明显过拟合，因此应使用保存的最佳权重，而不是第 20 轮权重。",
        "B 组后期验证损失更稳定，但最高验证 Macro-F1 仍略低于 A 组。"
        "这次 Adam 与 AdamW 使用相同的非零衰减系数，而二者衰减机制不同，"
        "不能据此概括所有超参数下的优化器优劣。",
        "", "以上为固定一次划分、一个训练种子的观察，不能据此认定某个组件普遍无效或改进具有统计显著性。"
        "从 20 轮中选择最佳轮次以及比较多个配置都会对验证集产生选择偏差，"
        "最终泛化结果需在锁定配置后，用保留测试集独立评估一次。", "",
        "## 曲线", "",
        "![验证损失](validation_loss.png)", "",
        "![验证 Macro-F1](validation_macro_f1.png)", "",
        "![优化与正则化](optimization_regularization_loss.png)", "",
        "![组件消融](ablation_loss.png)", "",
        "## 文件", "",
        "- comparison.csv：各组指标、相对 A 的变化、训练耗时及显存。",
        "- A 至 H 文件夹：config.json、逐轮 history.json 和 history.jsonl、best.pt、"
        "metrics.json、val_predictions.npz。",
        "- environment.json：软件、硬件、精度、确定性设置及数据指纹。",
        "- ../data/prepared：清洗记录、训练词表、划分行号与数据统计。", "",
        "已复核保存预测计算的指标、最佳轮次、完整 20 轮日志、公共初始化一致性与数据指纹。", "",
    ]
    (output / "实验结果汇总.md").write_text("\n".join(lines), encoding="utf-8")
    (output / "selected_model.json").write_text(json.dumps({
        "group": selected, "config": best["config"], "best_epoch": best["best_epoch"],
        "validation": best["validation"], "test_evaluated": False,
        "selection_rule": env["selection_rule"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(comparison[["group", "best_epoch", "accuracy", "precision", "recall", "f1", "macro_f1"]]
          .to_string(index=False), flush=True)
    print(f"Selected by validation: {selected}; test remains unevaluated.", flush=True)
    print("PASS: all 8 groups, 20 epochs each, saved-prediction metric checks, common initialization/data")


if __name__ == "__main__":
    main()
