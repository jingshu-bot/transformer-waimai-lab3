"""Verify and summarize the paired dropout study on the fixed validation set."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_experiments import metrics


def load_run(root):
    run = json.loads((root / "A/metrics.json").read_text(encoding="utf-8"))
    history = json.loads((root / "A/history.json").read_text(encoding="utf-8"))
    assert len(history) == run["epochs_completed"] == 20
    assert [r["epoch"] for r in history] == list(range(1, 21))
    best = max(history, key=lambda r: (r["val_macro_f1"], -r["val_loss"]))
    assert run["best_epoch"] == best["epoch"]
    assert not run["test_evaluated"]
    with np.load(root / "A/val_predictions.npz") as saved:
        recalculated = metrics(saved["y_true"], saved["y_pred"])
        for key in ["accuracy", "precision", "recall", "f1", "macro_f1"]:
            assert abs(recalculated[key] - run["validation"][key]) < 1e-12
        row_ids = saved["source_row_id"].copy()
        truth = saved["y_true"].copy()
    return run, history, row_ids, truth


def main():
    output = Path("results_dropout_comparison")
    output.mkdir(exist_ok=True)
    paths = {
        (42, 0.2): Path("results"),
        (42, 0.3): Path("results_dropout_03"),
        **{(seed, dropout): Path(
            f"results_dropout_followup/seed_{seed}/dropout_{str(dropout).replace('.', '')}"
        ) for seed in [43, 44] for dropout in [0.2, 0.3]},
    }
    runs = {}
    histories = {}
    rows = []
    paired_deltas = []
    for seed in [42, 43, 44]:
        base = None
        for dropout in [0.2, 0.3]:
            root = paths[seed, dropout]
            run, history, row_ids, truth = load_run(root)
            assert run["config"]["seed"] == seed
            assert run["config"]["dropout"] == dropout
            if dropout == 0.2:
                base = (run, row_ids, truth)
            else:
                base_run, base_ids, base_truth = base
                difference = {k for k in base_run["config"]
                              if base_run["config"][k] != run["config"][k]}
                assert difference == {"dropout"}
                assert run["parameter_count"] == base_run["parameter_count"]
                assert run["data_fingerprint"] == base_run["data_fingerprint"]
                assert (run["initial_common_parameter_sha256"]
                        == base_run["initial_common_parameter_sha256"])
                np.testing.assert_array_equal(row_ids, base_ids)
                np.testing.assert_array_equal(truth, base_truth)
                paired_deltas.append(100 * (run["validation"]["macro_f1"]
                                           - base_run["validation"]["macro_f1"]))
            runs[seed, dropout] = run
            histories[seed, dropout] = history
            rows.append({
                "seed": seed, "dropout": dropout, "best_epoch": run["best_epoch"],
                **{k: run["validation"][k] for k in
                   ["accuracy", "precision", "recall", "f1", "macro_f1", "loss"]},
                "last_train_loss": history[-1]["train_loss"],
                "last_val_loss": history[-1]["val_loss"],
                "last_val_macro_f1": history[-1]["val_macro_f1"],
                "output_directory": str(root),
            })
    assert len({r["data_fingerprint"] for r in runs.values()}) == 1
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "comparison.csv", index=False, encoding="utf-8-sig")
    aggregate = {}
    for dropout in [0.2, 0.3]:
        part = frame[frame["dropout"] == dropout]
        aggregate[str(dropout)] = {
            key: {"mean": float(part[key].mean()), "sample_std": float(part[key].std(ddof=1))}
            for key in ["accuracy", "precision", "recall", "f1", "macro_f1", "loss",
                        "last_train_loss", "last_val_loss", "last_val_macro_f1"]
        }
    summary = {
        "seeds": [42, 43, 44], "fixed_data_split_seed": 42,
        "aggregate": aggregate, "paired_macro_f1_deltas_pp": paired_deltas,
        "mean_macro_f1_delta_pp": float(np.mean(paired_deltas)),
        "test_evaluated": False,
        "checks": "20 epochs per run; saved-prediction metrics; best epochs; same data, "
                  "labels, initial parameters and configs except dropout within each seed",
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.2})
    colors = {0.2: "#2369A8", 0.3: "#D87516"}
    epochs = np.arange(1, 21)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey="row")
    for col, seed in enumerate([42, 43, 44]):
        for dropout in [0.2, 0.3]:
            history = histories[seed, dropout]
            label = f"Dropout={dropout}"
            axes[0, col].plot(epochs, [r["val_loss"] for r in history],
                              color=colors[dropout], label=label)
            axes[1, col].plot(epochs, [r["val_macro_f1"] for r in history],
                              color=colors[dropout], label=label)
        axes[0, col].set_title(f"Training seed {seed}")
        axes[0, col].legend()
        axes[1, col].set_xlabel("Epoch")
        axes[1, col].set_xticks([1, 5, 10, 15, 20])
    axes[0, 0].set_ylabel("Validation cross-entropy loss")
    axes[1, 0].set_ylabel("Validation Macro-F1")
    fig.suptitle("Dropout comparison on one fixed validation split")
    fig.tight_layout()
    fig.savefig(output / "paired_curves.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for dropout in [0.2, 0.3]:
        for ax, metric in zip(axes, ["val_loss", "val_macro_f1"]):
            values = np.array([[r[metric] for r in histories[seed, dropout]]
                               for seed in [42, 43, 44]])
            mean = values.mean(axis=0)
            std = values.std(axis=0, ddof=1)
            ax.plot(epochs, mean, color=colors[dropout], label=f"Dropout={dropout}")
            ax.fill_between(epochs, mean - std, mean + std, color=colors[dropout], alpha=0.12)
            ax.set(xlabel="Epoch", xticks=[1, 5, 10, 15, 20])
            ax.legend()
    axes[0].set_ylabel("Validation cross-entropy loss")
    axes[1].set_ylabel("Validation Macro-F1")
    fig.suptitle("Mean and sample standard deviation across 3 training seeds")
    fig.tight_layout()
    fig.savefig(output / "mean_curves.png", dpi=180)
    plt.close(fig)
    delta = summary["mean_macro_f1_delta_pp"]
    direction = "提高" if delta > 0 else "降低"
    all_improved = all(value > 0 for value in paired_deltas)
    lines = [
        "# Dropout 调整实验结果", "",
        "本次将完整模型 Dropout 从 0.2 调整为 0.3，模型结构、优化器、学习率、权重衰减、"
        "batch size、20 轮预算及选模标准一致。训练种子为 42、43、44，数据划分始终固定为原始划分。",
        "每个训练种子都重新初始化模型；相同种子的两种 Dropout 共享初始参数和每轮样本顺序。"
        "种子 42 的 Dropout=0.2 使用原始 A 组结果，其余五次为新增训练。测试集未参与本次评估。", "",
        "## 最佳验证结果", "",
        "每次运行均在 20 轮中选择验证 Macro-F1 最高的权重，平分时选验证损失较低的轮次。"
        "Precision、Recall、F1 以 label=1 为正类。", "",
        "| 训练种子 | Dropout | 最佳轮次 | Accuracy | Precision | Recall | F1 | Macro-F1 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(f"| {row['seed']} | {row['dropout']} | {row['best_epoch']} | "
                     + " | ".join(f"{row[key]:.2%}" for key in
                                  ["accuracy", "precision", "recall", "f1", "macro_f1"]) + " |")
    lines += ["", "均值 ± 样本标准差，单位为百分比；标准差来自三个训练种子。", "",
              "| Dropout | Accuracy | Macro-F1 | 第 20 轮验证损失均值 |",
              "|---:|---:|---:|---:|"]
    for dropout in [0.2, 0.3]:
        agg = aggregate[str(dropout)]
        lines.append(f"| {dropout} | {agg['accuracy']['mean'] * 100:.2f} ± "
                     f"{agg['accuracy']['sample_std'] * 100:.2f} | "
                     f"{agg['macro_f1']['mean'] * 100:.2f} ± {agg['macro_f1']['sample_std'] * 100:.2f} | "
                     f"{agg['last_val_loss']['mean']:.4f} |")
    lines += ["", "## 观察与结论", "",
              f"最佳验证 Macro-F1 的三种子均值{direction} {abs(delta):.2f} 个百分点。",
              "三个训练种子的 Macro-F1 均有提高。" if all_improved
              else "三个训练种子的结果没有一致提高，不能把单个种子的提升概括为稳定收益。",
              "各组后期是否过拟合，应结合完整曲线判断。提高最佳分类分数与消除后期过拟合是两件事，"
              "不能因为某次分数提高，就写成过拟合已经解决。",
              "这三次运行只改变训练随机性，没有改变数据划分；结果尚不能代表不同数据划分上的稳定性，"
              "也没有进行统计显著性检验。测试集继续保留到最终配置确定后评估一次。", "",
              "## 曲线", "", "![各训练种子对比](paired_curves.png)", "",
              "![三种子均值与标准差](mean_curves.png)", "",
              "## 验证", "",
              "已复核六次运行的逐轮日志、最佳轮次、保存预测的分类指标、数据指纹、"
              "验证样本行号、公共参数初始化，以及每对配置仅 Dropout 不同。", ""]
    (output / "Dropout对比结果.md").write_text("\n".join(lines), encoding="utf-8")
    print(frame[["seed", "dropout", "best_epoch", "accuracy", "macro_f1", "last_val_loss"]]
          .to_string(index=False), flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("PASS: paired configs, initialization, data, logs, predictions and selected epochs")


if __name__ == "__main__":
    main()
