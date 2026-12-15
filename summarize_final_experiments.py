"""Validate all 24 smoothed experiments and report three-seed comparisons."""

from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from model import SentimentTransformer
from run_experiments import configurations, evaluate, metrics, seed_everything, write_json
from summarize_results import NAMES


ROOT = Path("results_final_ls01")
SEEDS = [42, 43, 44]
GROUPS = list("ABCDEFGH")


def display_delta(value):
    return f"{(0.0 if abs(value) < 0.005 else value):+.2f}"


def verify_runs():
    prepared = Path("data/prepared")
    fingerprint = hashlib.sha256()
    for filename in ["train.npz", "val.npz", "vocab.json", "splits.json"]:
        fingerprint.update((prepared / filename).read_bytes())
    fingerprint = fingerprint.hexdigest()
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed" and manifest["completed_runs"] == 24
    assert manifest["data_fingerprint"] == fingerprint
    torch.set_num_threads(4)
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(prepared / "val.npz") as saved:
        x = torch.from_numpy(saved["x"]).to(device)
        y = torch.from_numpy(saved["y"]).to(device)
        row_ids = saved["source_row_id"].copy()
    ordinary_ce = nn.CrossEntropyLoss()
    records, histories, rows, replay_errors = {}, {}, [], []
    for seed in SEEDS:
        for base_config in configurations():
            group = base_config.group
            directory = ROOT / f"seed_{seed}" / group
            result = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
            history = json.loads((directory / "history.json").read_text(encoding="utf-8"))
            expected = asdict(replace(base_config, seed=seed, label_smoothing=0.1))
            assert result["config"] == expected, (group, seed)
            assert result["data_fingerprint"] == fingerprint
            assert result["epochs_completed"] == len(history) == 20
            assert [r["epoch"] for r in history] == list(range(1, 21))
            assert not result["test_evaluated"]
            assert "label_smoothing=0" in result["loss_definitions"]["validation_loss"]
            jsonl = [json.loads(line) for line in (directory / "history.jsonl").read_text(
                encoding="utf-8").splitlines() if line.strip()]
            assert jsonl == history
            best = max(history, key=lambda r: (r["val_macro_f1"], -r["val_loss"]))
            assert best["epoch"] == result["best_epoch"]
            with np.load(directory / "val_predictions.npz") as saved:
                np.testing.assert_array_equal(saved["source_row_id"], row_ids)
                np.testing.assert_array_equal(saved["y_true"], y.cpu().numpy())
                recomputed = metrics(saved["y_true"], saved["y_pred"])
                predicted = saved["y_pred"].copy()
                probabilities = saved["positive_probability"].copy()
            checkpoint = torch.load(directory / "best.pt", map_location=device, weights_only=True)
            assert checkpoint["epoch"] == result["best_epoch"]
            assert checkpoint["config"] == expected
            model = SentimentTransformer(checkpoint["vocab_size"], **expected).to(device)
            model.load_state_dict(checkpoint["model_state"])
            replay, replay_pred, replay_prob = evaluate(model, x, y, 128, ordinary_ce)
            error = abs(replay["loss"] - result["validation"]["loss"])
            replay_errors.append(error)
            assert error < 1e-6
            assert abs(replay["loss"] - best["val_loss"]) < 1e-6
            np.testing.assert_array_equal(replay_pred, predicted)
            np.testing.assert_allclose(replay_prob, probabilities, rtol=1e-5, atol=1e-6)
            for key in ["accuracy", "precision", "recall", "f1", "macro_precision",
                        "macro_recall", "macro_f1"]:
                assert abs(recomputed[key] - result["validation"][key]) < 1e-12
                assert abs(replay[key] - result["validation"][key]) < 1e-12
            if group == "A":
                provenance = json.loads((directory / "reuse_provenance.json").read_text(encoding="utf-8"))
                for filename, digest in provenance["file_sha256"].items():
                    assert hashlib.sha256((directory / filename).read_bytes()).hexdigest() == digest
            else:
                assert (result["initial_common_parameter_sha256"]
                        == records["A", seed]["initial_common_parameter_sha256"])
            records[group, seed], histories[group, seed] = result, history
            rows.append({
                "group": group, "name": NAMES[group], "seed": seed,
                "best_epoch": result["best_epoch"],
                **{k: result["validation"][k] for k in
                   ["accuracy", "precision", "recall", "f1", "macro_precision", "macro_recall", "macro_f1", "loss"]},
                "last_val_loss": history[-1]["val_loss"],
                "last_val_macro_f1": history[-1]["val_macro_f1"],
                "parameters": result["parameter_count"],
                "training_seconds": result["training_seconds"],
                "peak_gpu_allocated_mb": result["peak_gpu_allocated_mb"],
                "source_directory": str(directory),
            })
            print(f"VERIFIED {group}, seed={seed}, best_epoch={result['best_epoch']}, "
                  f"Macro-F1={replay['macro_f1']:.4f}", flush=True)
    return records, histories, pd.DataFrame(rows), max(replay_errors)


def aggregate_results(frame, records):
    rows = []
    for group in GROUPS:
        part = frame[frame["group"] == group]
        deltas = [100 * (records[group, seed]["validation"]["macro_f1"]
                         - records["A", seed]["validation"]["macro_f1"]) for seed in SEEDS]
        rows.append({
            "group": group, "name": NAMES[group], "parameters": int(part["parameters"].iloc[0]),
            "best_epochs": part["best_epoch"].tolist(),
            **{key + suffix: float(part[key].mean() if suffix == "_mean" else part[key].std(ddof=1))
               for key in ["accuracy", "precision", "recall", "f1", "macro_precision", "macro_recall",
                           "macro_f1", "loss", "last_val_loss", "last_val_macro_f1", "training_seconds"]
               for suffix in ["_mean", "_sample_std"]},
            "delta_macro_f1_pp": float(np.mean(deltas)),
            "paired_macro_f1_deltas_pp": deltas,
            "paired_delta_sample_std_pp": float(np.std(deltas, ddof=1)),
        })
    return rows


def mean_and_std(histories, group, key):
    values = np.array([[row[key] for row in histories[group, seed]] for seed in SEEDS])
    return values.mean(axis=0), values.std(axis=0, ddof=1)


def plot_results(histories, aggregate):
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.2})
    epochs = np.arange(1, 21)
    palette = plt.get_cmap("tab10")
    labels = {c.group: c.name for c in configurations()}
    for key, filename, ylabel in [
        ("val_loss", "validation_loss.png", "Validation ordinary cross-entropy"),
        ("val_macro_f1", "validation_macro_f1.png", "Validation Macro-F1"),
        ("train_unsmoothed_loss", "training_ordinary_loss.png", "Training ordinary cross-entropy"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 5.5))
        for index, group in enumerate(GROUPS):
            mean, std = mean_and_std(histories, group, key)
            ax.plot(epochs, mean, color=palette(index), label=f"{group}: {labels[group]}")
            ax.fill_between(epochs, mean - std, mean + std, color=palette(index), alpha=0.07)
        ax.set(xlabel="Epoch", ylabel=ylabel, xticks=[1, 5, 10, 15, 20])
        ax.legend(fontsize=8, ncol=2)
        ax.set_title("Label smoothing=0.1; mean and sample SD across 3 training seeds", fontsize=11)
        fig.tight_layout()
        fig.savefig(ROOT / filename, dpi=180)
        plt.close(fig)
    for groups, filename, title in [
        ("BCD", "optimization_regularization_loss.png", "Optimization and regularization"),
        ("EFGH", "ablation_loss.png", "Encoder component ablations"),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
        for ax, group in zip(axes.flat, groups):
            for compared, color in [("A", "#2369A8"), (group, "#D87516")]:
                mean, std = mean_and_std(histories, compared, "val_loss")
                ax.plot(epochs, mean, color=color, label=f"{compared}: {labels[compared]}")
                ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.1)
            ax.set(xlabel="Epoch", ylabel="Validation ordinary CE", xticks=[1, 5, 10, 15, 20])
            ax.legend(fontsize=8)
        if len(groups) == 3:
            ax = axes.flat[-1]
            for key, label, color in [
                ("train_unsmoothed_loss", "Train ordinary CE", "#2369A8"),
                ("val_loss", "Validation ordinary CE", "#D87516"),
            ]:
                mean, std = mean_and_std(histories, "A", key)
                ax.plot(epochs, mean, color=color, label=label)
                ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.1)
            ax.set(title="A: full model", xlabel="Epoch", ylabel="Ordinary CE", xticks=[1, 5, 10, 15, 20])
            ax.legend(fontsize=8)
        fig.suptitle(title + "; label smoothing=0.1, 3 training seeds")
        fig.tight_layout()
        fig.savefig(ROOT / filename, dpi=180)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, key, label in zip(axes, ["accuracy", "macro_f1"], ["Accuracy", "Macro-F1"]):
        values = [row[key + "_mean"] for row in aggregate]
        errors = [row[key + "_sample_std"] for row in aggregate]
        ax.bar(GROUPS, values, yerr=errors, color="#497DA3", capsize=3)
        ax.set(xlabel="Experiment group", ylabel=f"Validation {label}", ylim=(0, 1))
        for index, value in enumerate(values):
            ax.text(index, value + errors[index] + 0.012, f"{value:.1%}", ha="center", fontsize=8)
    fig.suptitle("Best-epoch validation scores: mean and sample SD over 3 training seeds")
    fig.tight_layout()
    fig.savefig(ROOT / "validation_metrics.png", dpi=180)
    plt.close(fig)


def write_report(aggregate, records, replay_error):
    ranking = sorted(aggregate, key=lambda row: (-row["macro_f1_mean"], row["loss_mean"]))
    write_json(ROOT / "validation_ranking.json", {
        "criterion": "Mean of best-epoch validation Macro-F1 across seeds; tie: mean ordinary CE",
        "ranking": [row["group"] for row in ranking],
        "training_seeds": SEEDS, "test_evaluated": False,
        "checkpoint_candidates": {
            row["group"]: [str(ROOT / f"seed_{seed}" / row["group"] / "best.pt") for seed in SEEDS]
            for row in ranking
        },
    })
    data = json.loads(Path("data/prepared/data_summary.json").read_text(encoding="utf-8"))
    environment = json.loads((ROOT / "seed_42/environment.json").read_text(encoding="utf-8"))
    best = ranking[0]
    baseline = aggregate[0]
    lines = [
        "# 标签平滑版八组实验结果", "",
        "八组统一使用标签平滑 0.1，各运行训练种子 42、43、44，每次完整训练 20 轮。"
        "共二十四次运行、480 轮日志；A 组三次复用已经完成的同配置结果，B 至 H 为本次新增二十一次训练。",
        f"按三种子平均最佳验证 Macro-F1，最高为 {best['group']} 组（{best['name']}），"
        f"Macro-F1 为 {best['macro_f1_mean']:.2%} ± {best['macro_f1_sample_std']:.2%}。"
        "本批次对比结果均来自验证集，独立测试在确定模型后单独执行。", "",
        "## 数据与训练设置", "",
        f"原始评论 {data['source_rows']} 条，去除 {data['conflicting_texts']} 组标签冲突文本涉及的 "
        f"{data['conflicting_rows_removed']} 条记录，保留 {data['clean_rows']} 条。"
        "训练、验证、测试样本数分别为 9,578、1,197、1,198，分层划分种子固定为 42。",
        f"jieba 分词，HMM=False，不去停用词。词表只从训练集构建，共 {data['vocab_size']} 项，"
        "含 PAD 和 UNK；最低词频 2，序列长度 40。所有组与全部训练种子复用同一份划分和词表。",
        "公共参数：batch size 128，学习率 0.001，20 轮，d_model=128，d_ff=256，"
        "两层编码器，梯度裁剪范数 1.0，标签平滑 0.1。采用 FP32、关闭 TF32，启用确定性算法。",
        "完整模型为四头手写注意力、正弦位置编码、两处残差与后置 LayerNorm，"
        "分类头采用忽略 PAD 的均值池化。A 组使用 AdamW、Dropout=0.2、权重衰减 0.01。",
        f"硬件为 {environment['gpu']}，Python {environment['python']}，"
        f"PyTorch {environment['packages']['torch']}。", "",
        "| 组别 | 相对 A 的唯一对比因素 |",
        "|---|---|",
        "| A | 完整模型 |",
        "| B | 改用 Adam，权重衰减系数仍为 0.01 |",
        "| C | 全部 Dropout 概率设为 0 |",
        "| D | 权重衰减系数设为 0 |",
        "| E | 去掉位置编码 |",
        "| F | 四头改为单头，保持 d_model=128 |",
        "| G | 去掉每个编码器块的两处残差连接 |",
        "| H | 去掉编码器块中的 LayerNorm |", "",
        "上述八组均保留标签平滑 0.1。C 组仍保留标签平滑和权重衰减，D 组仍保留标签平滑和 Dropout。"
        "B 组 Adam 的 L2 正则化与 AdamW 的解耦权重衰减机制不同，不能将相同数值等同于相同作用强度。",
        "每次运行从头初始化并训练，相同训练种子的各组共享初始公共参数及每轮样本顺序。"
        "A 组为同配置已完成训练的复用，文件哈希及原运行环境保存在 reuse_provenance.json 中。", "",
        "## 验证指标", "",
        "每次运行按验证 Macro-F1 最高的轮次选模，平分时选普通验证交叉熵更低的轮次。"
        "先记录每次最佳轮次的指标，再对三个训练种子计算均值和样本标准差。"
        "Precision、Recall、F1 以 label=1 为正类，Macro-F1 为两类 F1 的算术平均。",
        "所有验证损失均使用不带标签平滑的普通交叉熵。训练目标带标签平滑，"
        "因此额外记录同批次的 train_unsmoothed_loss，以区分目标函数差异。", "",
        "| 组别 | Accuracy | Precision | Recall | F1 | Macro-F1 | 相对 A 百分点 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate:
        cells = [f"{row[key + '_mean'] * 100:.2f}% ± {row[key + '_sample_std'] * 100:.2f}%"
                 for key in ["accuracy", "precision", "recall", "f1", "macro_f1"]]
        lines.append(f"| {row['group']} | " + " | ".join(cells)
                     + f" | {display_delta(row['delta_macro_f1_pp'])} |")
    lines += ["", "## 每个训练种子的最佳轮次与 Macro-F1", "",
              "| 组别 | 种子 42 轮次 | Macro-F1 | 种子 43 轮次 | Macro-F1 | 种子 44 轮次 | Macro-F1 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for group in GROUPS:
        cells = []
        for seed in SEEDS:
            run = records[group, seed]
            cells += [str(run["best_epoch"]), f"{run['validation']['macro_f1']:.2%}"]
        lines.append(f"| {group} | " + " | ".join(cells) + " |")
    lines += ["", "## 对比观察", ""]
    for row in aggregate[1:]:
        deltas = "、".join(f"{v:+.2f}" for v in row["paired_macro_f1_deltas_pp"])
        lines.append(f"- {row['group']} 组（{row['name']}）相对 A 的平均验证 Macro-F1 变化 "
                     f"{display_delta(row['delta_macro_f1_pp'])} 个百分点；三个训练种子的对应差值为 {deltas} 个百分点。")
    lines += ["", f"完整 A 组第 20 轮的普通验证损失均值为 {baseline['last_val_loss_mean']:.4f}。"
              "标签平滑是在前轮对照后确定的公共正则化策略，其对损失的改善与最佳分类分数的变化应分开解释。",
              "上述结果只考察同一划分下的训练随机性，三个训练种子不是三个独立测试集。"
              "组间差异需结合标准差及逐种子变化判断，未进行统计显著性检验。"
              "某个消融组略高或略低，不能概括为该组件在所有任务中普遍有效或无效。",
              "多轮调参和配置比较使用了同一验证集，会产生选择偏差。"
              "最终泛化性能在配置确定后使用保留测试集单独评估，本批次本身只处理验证对比。", "",
              "## 曲线", "",
              "实线为三个训练种子的逐轮指标均值，阴影为均值上下一个样本标准差。", "",
              "![普通验证损失](validation_loss.png)", "",
              "![验证 Macro-F1](validation_macro_f1.png)", "",
              "![优化和正则化对比](optimization_regularization_loss.png)", "",
              "![组件消融对比](ablation_loss.png)", "",
              "训练普通交叉熵来自 train 模式下各批次的累计值；验证来自 eval 模式下的整轮模型。"
              "Dropout 状态及计算时点不同，应结合趋势分析，不能只比较两者绝对差值。", "",
              "## 文件与复核", "",
              "- comparison.csv：八组的均值、样本标准差、相对 A 的配对差值、参数量与耗时。",
              "- per_seed_comparison.csv：二十四次运行各自的指标、最佳轮次和路径。",
              "- seed_42、seed_43、seed_44：各包含 A 至 H 的最佳权重、配置、完整日志和验证预测。",
              "- manifest.json：批次、数据指纹及 A 组复用来源；summary.json：汇总与验证状态。",
              "- validation_ranking.json：按平均验证 Macro-F1 排序，保留全部种子的权重候选。", "",
              "补充的无编码器均值池化模型及长度、否定和转折线索分组分析见 "
              "[简单模型与分组分析](../results_mean_pooling_study/简单模型与分组分析.md)。"
              "该补充分析用于解释整体消融差异较小的现象，原八组指标保持原值。", "",
              "已核对二十四份配置、完整 20 轮日志、最佳轮次、数据指纹、验证行号及标签、"
              "公共参数初始化、A 组复用文件哈希和保存预测指标；并逐一加载最佳权重，用普通交叉熵重新验证。",
              f"重放损失与保存值的最大绝对差为 {replay_error:.3g}。原始实验和调参结果均保留。", ""]
    test_metrics_path = Path("results_final_test/metrics.json")
    if test_metrics_path.exists():
        final_test = json.loads(test_metrics_path.read_text(encoding="utf-8"))
        insertion = lines.index("## 曲线") - 1
        lines[insertion:insertion] = [
            "", "## 后续独立测试", "",
            "在验证实验完成后，锁定完整 A 组、训练种子 42、标签平滑 0.1 的第 2 轮权重，"
            f"对 1,198 条测试评论评估一次，Accuracy 为 {final_test['test']['accuracy']:.2%}，"
            f"Macro-F1 为 {final_test['test']['macro_f1']:.2%}。"
            "该结果来自单一锁定权重，不是三种子测试均值。",
            "[最终独立测试指标、混淆矩阵和错误分析](../results_final_test/最终泛化评估结果.md)。", "",
        ]
    (ROOT / "最终八组实验汇总.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    records, histories, frame, replay_error = verify_runs()
    aggregate = aggregate_results(frame, records)
    frame.to_csv(ROOT / "per_seed_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(aggregate).to_csv(ROOT / "comparison.csv", index=False, encoding="utf-8-sig")
    write_json(ROOT / "summary.json", {
        "groups": aggregate, "training_seeds": SEEDS, "label_smoothing": 0.1,
        "data_split_seed": 42, "runs_verified": 24, "epochs_per_run": 20,
        "additional_training_runs": 21, "reused_A_runs": 3,
        "maximum_checkpoint_loss_replay_error": replay_error, "test_evaluated": False,
    })
    plot_results(histories, aggregate)
    write_report(aggregate, records, replay_error)
    print(pd.DataFrame(aggregate)[["group", "accuracy_mean", "precision_mean", "recall_mean", "f1_mean",
                                    "macro_f1_mean", "macro_f1_sample_std", "delta_macro_f1_pp"]]
          .to_string(index=False), flush=True)
    print("PASS: 24 runs, 480 logged epochs, configs, copied A files, predictions and ordinary CE replay")


if __name__ == "__main__":
    main()
