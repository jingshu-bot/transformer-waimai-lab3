"""Compare the three pre-discussed overfitting interventions across training seeds."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_dropout import load_run


CASES = {
    "baseline": ("原完整模型", set()),
    "dropout_03": ("Dropout=0.3", {"dropout"}),
    "small_model": ("64 维模型", {"d_model", "d_ff"}),
    "lower_lr": ("学习率=0.0003", {"learning_rate"}),
}


def case_path(case, seed):
    if case == "baseline":
        return (Path("results") if seed == 42 else
                Path(f"results_dropout_followup/seed_{seed}/dropout_02"))
    if case == "dropout_03":
        return (Path("results_dropout_03") if seed == 42 else
                Path(f"results_dropout_followup/seed_{seed}/dropout_03"))
    return Path(f"results_{case}/seed_{seed}")


def main():
    output = Path("results_overfitting_comparison")
    output.mkdir(exist_ok=True)
    rows = []
    runs = {}
    histories = {}
    for seed in [42, 43, 44]:
        base = None
        for case, (name, expected_difference) in CASES.items():
            root = case_path(case, seed)
            run, history, ids, truth = load_run(root)
            assert run["config"]["seed"] == seed
            if case == "baseline":
                base = (run, ids, truth)
            else:
                reference, base_ids, base_truth = base
                changed = {key for key, value in reference["config"].items()
                           if value != run["config"][key]}
                assert changed == expected_difference, (case, changed)
                assert run["data_fingerprint"] == reference["data_fingerprint"]
                np.testing.assert_array_equal(ids, base_ids)
                np.testing.assert_array_equal(truth, base_truth)
                if case != "small_model":
                    assert (run["initial_common_parameter_sha256"]
                            == reference["initial_common_parameter_sha256"])
            runs[case, seed] = run
            histories[case, seed] = history
            rows.append({
                "case": case, "name": name, "seed": seed,
                "best_epoch": run["best_epoch"], "parameters": run["parameter_count"],
                **{key: run["validation"][key] for key in
                   ["accuracy", "precision", "recall", "f1", "macro_f1", "loss"]},
                "minimum_val_loss": min(r["val_loss"] for r in history),
                "last_train_loss": history[-1]["train_loss"],
                "last_val_loss": history[-1]["val_loss"],
                "last_val_macro_f1": history[-1]["val_macro_f1"],
                "source_directory": str(root),
            })
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "per_seed_comparison.csv", index=False, encoding="utf-8-sig")
    aggregate_rows = []
    for case, (name, _) in CASES.items():
        part = frame[frame["case"] == case]
        aggregate_rows.append({
            "case": case, "name": name, "parameters": int(part["parameters"].iloc[0]),
            **{key + suffix: float(part[key].mean() if suffix == "_mean" else part[key].std(ddof=1))
               for key in ["accuracy", "recall", "macro_f1", "loss", "last_val_loss",
                           "last_val_macro_f1", "minimum_val_loss"]
               for suffix in ["_mean", "_sample_std"]},
            "best_epochs": part["best_epoch"].tolist(),
        })
    baseline = aggregate_rows[0]
    for row in aggregate_rows:
        row["delta_macro_f1_pp"] = 100 * (row["macro_f1_mean"] - baseline["macro_f1_mean"])
        row["paired_macro_f1_deltas_pp"] = [100 * (
            runs[row["case"], seed]["validation"]["macro_f1"]
            - runs["baseline", seed]["validation"]["macro_f1"]
        ) for seed in [42, 43, 44]]
    pd.DataFrame(aggregate_rows).to_csv(output / "aggregate_comparison.csv", index=False,
                                        encoding="utf-8-sig")
    best = max(aggregate_rows, key=lambda row: row["macro_f1_mean"])
    summary = {
        "cases": aggregate_rows, "training_seeds": [42, 43, 44],
        "data_split_seed": 42, "runs_verified": len(rows),
        "new_training_runs": 11, "epochs_per_run": 20,
        "highest_mean_validation_macro_f1_case": best["case"],
        "test_evaluated": False,
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.2})
    epochs = np.arange(1, 21)
    colors = ["#2369A8", "#D87516", "#339759", "#8955A6"]
    labels = ["Original model", "Dropout=0.3", "d_model=64, d_ff=128", "Learning rate=0.0003"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for case, color, label in zip(CASES, colors, labels):
        for ax, metric in zip(axes, ["val_loss", "val_macro_f1"]):
            values = np.array([[r[metric] for r in histories[case, seed]] for seed in [42, 43, 44]])
            mean, std = values.mean(axis=0), values.std(axis=0, ddof=1)
            ax.plot(epochs, mean, label=label, color=color)
            ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.08)
            ax.set(xlabel="Epoch", xticks=[1, 5, 10, 15, 20])
    axes[0].set_ylabel("Validation cross-entropy loss")
    axes[1].set_ylabel("Validation Macro-F1")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.suptitle("Three training seeds on one fixed split: mean and sample standard deviation")
    fig.tight_layout()
    fig.savefig(output / "comparison_curves.png", dpi=180)
    plt.close(fig)
    lines = [
        "# 过拟合改进方案复验结果", "",
        "原完整模型与三个候选方案，均在原始固定数据划分上使用训练种子 42、43、44，"
        "每次完整训练 20 轮。每个候选分别与原完整模型对照，没有将多个改动组合。",
        "共比较十二次运行，其中原始 A 组的一次训练复用已有结果，其余十一次为本次新增训练。"
        "测试集没有参与本次训练、调参或指标计算。", "",
        "## 三训练种子汇总", "",
        "Accuracy 和 Macro-F1 为每次运行最佳验证 Macro-F1 对应轮次的指标，再计算三个种子的均值和样本标准差。"
        "第 20 轮损失用于观察相同训练预算下后期过拟合的程度，不能代替最佳权重的分类指标。", "",
        "| 配置 | 参数量 | Accuracy 均值 ± 标准差 | Macro-F1 均值 ± 标准差 | 相对原模型百分点 | 第 20 轮验证损失均值 | 最佳轮次 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in aggregate_rows:
        lines.append(f"| {row['name']} | {row['parameters']:,} | "
                     f"{row['accuracy_mean'] * 100:.2f}% ± {row['accuracy_sample_std'] * 100:.2f}% | "
                     f"{row['macro_f1_mean'] * 100:.2f}% ± {row['macro_f1_sample_std'] * 100:.2f}% | "
                     f"{row['delta_macro_f1_pp']:+.2f} | {row['last_val_loss_mean']:.4f} | "
                     + "/".join(str(e) for e in row["best_epochs"]) + " |")
    lines += ["", "## 各训练种子的最佳验证 Macro-F1", "",
              "| 训练种子 | 原完整模型 | Dropout=0.3 | 64 维模型 | 学习率 0.0003 |",
              "|---:|---:|---:|---:|---:|"]
    for seed in [42, 43, 44]:
        lines.append(f"| {seed} | " + " | ".join(
            f"{runs[case, seed]['validation']['macro_f1']:.2%}" for case in CASES
        ) + " |")
    lines += ["", "## 结论", "",
              f"按三个训练种子的平均验证 Macro-F1，当前最高为“{best['name']}”，"
              f"均值 {best['macro_f1_mean']:.2%}，相对原模型变化 {best['delta_macro_f1_pp']:+.2f} 个百分点。",
              "上述差异仍需结合标准差及逐种子结果判断，未进行统计显著性检验。"
              "三种方案都不能预先视为确定有效的改进，更不能仅挑选某个种子最高的结果。",
              "所有方案仍存在后期验证损失升高的现象。较低的后期损失代表在此预算下部分缓解，"
              "不代表过拟合被完全解决；现阶段仍应使用保存的最佳验证权重。",
              "降低学习率同时减慢了学习进程，不能只按相同轮数下的较低末期损失，"
              "推断它具有独立的正则化效果。",
              "更窄的模型参数量由 798,338 降至 333,634，保留 2 层、4 头及全部编码器组件。"
              "结构维度不同意味着其初始参数无法与原模型逐项相同；其余两种候选与原模型在相同种子下共享初始参数。",
              "本次仅考察训练随机性，未更换数据划分。所有配置共用原训练词表与验证集。", "",
              "## 训练曲线", "", "![三种方案与原完整模型对比](comparison_curves.png)", "",
              "## 文件与复核", "",
              "per_seed_comparison.csv 包含逐种子的 Accuracy、Precision、Recall、F1、Macro-F1、"
              "验证损失、最佳轮次和来源路径；aggregate_comparison.csv 与 summary.json 为汇总。",
              "已复核十二次运行的完整日志、最佳轮次、保存预测指标、数据指纹、验证样本与标签，"
              "并确认每个候选仅改变预先指定配置。原八组实验结果保留。", ""]
    (output / "过拟合改进对比.md").write_text("\n".join(lines), encoding="utf-8")
    print(pd.DataFrame(aggregate_rows)[["name", "accuracy_mean", "macro_f1_mean", "macro_f1_sample_std",
                                       "delta_macro_f1_pp", "last_val_loss_mean", "best_epochs"]]
          .to_string(index=False), flush=True)
    print("PASS: 12 runs, configs, same validation samples, saved-prediction metrics and best epochs")


if __name__ == "__main__":
    main()
