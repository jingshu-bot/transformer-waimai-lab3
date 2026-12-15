"""Verify label smoothing / weight decay against the three existing A controls."""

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

from compare_dropout import load_run
from model import SentimentTransformer
from run_experiments import evaluate, seed_everything


CASES = {
    "baseline": {"name": "原完整模型", "label": "Original model", "changes": {}},
    "ls_005": {"name": "标签平滑 0.05", "label": "Label smoothing=0.05",
               "changes": {"label_smoothing": 0.05}},
    "ls_01": {"name": "标签平滑 0.1", "label": "Label smoothing=0.1",
              "changes": {"label_smoothing": 0.1}},
    "wd_005": {"name": "权重衰减 0.05", "label": "Weight decay=0.05",
               "changes": {"weight_decay": 0.05}},
    "wd_01": {"name": "权重衰减 0.1", "label": "Weight decay=0.1",
              "changes": {"weight_decay": 0.1}},
}


def source_path(case, seed):
    if case == "baseline":
        return (Path("results") if seed == 42 else
                Path(f"results_dropout_followup/seed_{seed}/dropout_02"))
    return Path(f"results_regularization_followup/{case}/seed_{seed}")


def main():
    output = Path("results_regularization_comparison")
    output.mkdir(exist_ok=True)
    prepared = Path("data/prepared")
    data_hash = hashlib.sha256()
    for filename in ["train.npz", "val.npz", "vocab.json", "splits.json"]:
        data_hash.update((prepared / filename).read_bytes())
    fingerprint = data_hash.hexdigest()
    torch.set_num_threads(4)
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(prepared / "val.npz") as saved_val:
        val_x = torch.from_numpy(saved_val["x"]).to(device)
        val_y = torch.from_numpy(saved_val["y"]).to(device)
        val_ids = saved_val["source_row_id"].copy()
    ordinary_ce = nn.CrossEntropyLoss()
    histories = {}
    runs = {}
    rows = []
    checkpoint_errors = []
    for seed in [42, 43, 44]:
        baseline = None
        for case, definition in CASES.items():
            root = source_path(case, seed)
            run, history, ids, truth = load_run(root)
            config = {"label_smoothing": 0.0, **run["config"]}
            assert config["seed"] == seed
            assert run["data_fingerprint"] == fingerprint
            np.testing.assert_array_equal(ids, val_ids)
            np.testing.assert_array_equal(truth, val_y.cpu().numpy())
            if case == "baseline":
                baseline = run
                expected_config = config
            else:
                expected_config = {"label_smoothing": 0.0, **baseline["config"],
                                   **definition["changes"]}
                assert config == expected_config, (seed, case)
                assert run["parameter_count"] == baseline["parameter_count"]
                assert (run["initial_common_parameter_sha256"]
                        == baseline["initial_common_parameter_sha256"])
            assert config == expected_config
            checkpoint = torch.load(root / "A/best.pt", map_location=device, weights_only=True)
            assert checkpoint["epoch"] == run["best_epoch"]
            model = SentimentTransformer(checkpoint["vocab_size"], **config).to(device)
            model.load_state_dict(checkpoint["model_state"])
            replay, predicted, probability = evaluate(
                model, val_x, val_y, config["batch_size"], ordinary_ce
            )
            loss_error = abs(replay["loss"] - run["validation"]["loss"])
            assert loss_error < 1e-6, (case, seed, replay["loss"], run["validation"]["loss"])
            checkpoint_errors.append(loss_error)
            with np.load(root / "A/val_predictions.npz") as predictions:
                np.testing.assert_array_equal(predicted, predictions["y_pred"])
                np.testing.assert_allclose(probability, predictions["positive_probability"],
                                           rtol=1e-5, atol=1e-6)
            selected = history[run["best_epoch"] - 1]
            assert abs(selected["val_loss"] - replay["loss"]) < 1e-6
            for key in ["accuracy", "precision", "recall", "f1", "macro_f1"]:
                assert abs(replay[key] - run["validation"][key]) < 1e-12
            if case != "baseline":
                assert "label_smoothing=0" in run["loss_definitions"]["validation_loss"]
                assert all("train_unsmoothed_loss" in row for row in history)
            runs[case, seed] = run
            histories[case, seed] = history
            rows.append({
                "case": case, "name": definition["name"], "seed": seed,
                "label_smoothing": config["label_smoothing"],
                "weight_decay": config["weight_decay"],
                "best_epoch": run["best_epoch"],
                **{k: run["validation"][k] for k in
                   ["accuracy", "precision", "recall", "f1", "macro_f1", "loss"]},
                "minimum_val_loss": min(r["val_loss"] for r in history),
                "first_val_loss": history[0]["val_loss"],
                "last_val_loss": history[-1]["val_loss"],
                "last_val_macro_f1": history[-1]["val_macro_f1"],
                "selected_brier_score": float(np.mean((probability - truth) ** 2)),
                "source_directory": str(root),
            })
            print(f"VERIFIED {case}, seed={seed}: selected_epoch={run['best_epoch']}, "
                  f"Macro-F1={replay['macro_f1']:.4f}, ordinary_CE={replay['loss']:.4f}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "per_seed_comparison.csv", index=False, encoding="utf-8-sig")
    aggregates = []
    for case, definition in CASES.items():
        part = frame[frame["case"] == case]
        aggregates.append({
            "case": case, "name": definition["name"],
            "best_epochs": part["best_epoch"].tolist(),
            **{key + suffix: float(part[key].mean() if suffix == "_mean" else part[key].std(ddof=1))
               for key in ["accuracy", "precision", "recall", "f1", "macro_f1", "loss",
                           "minimum_val_loss", "first_val_loss", "last_val_loss",
                           "last_val_macro_f1", "selected_brier_score"]
               for suffix in ["_mean", "_sample_std"]},
        })
    reference = aggregates[0]
    for aggregate in aggregates:
        case = aggregate["case"]
        aggregate["delta_macro_f1_pp"] = 100 * (aggregate["macro_f1_mean"] - reference["macro_f1_mean"])
        aggregate["paired_macro_f1_deltas_pp"] = [100 * (
            runs[case, seed]["validation"]["macro_f1"]
            - runs["baseline", seed]["validation"]["macro_f1"]
        ) for seed in [42, 43, 44]]
        aggregate["last_loss_reduction_percent"] = 100 * (
            1 - aggregate["last_val_loss_mean"] / reference["last_val_loss_mean"]
        )
    pd.DataFrame(aggregates).to_csv(output / "aggregate_comparison.csv", index=False,
                                   encoding="utf-8-sig")
    best = max(aggregates, key=lambda r: r["macro_f1_mean"])
    minimum_late_loss = min(aggregates, key=lambda r: r["last_val_loss_mean"])
    smoothing_01 = next(r for r in aggregates if r["case"] == "ls_01")
    summary = {
        "cases": aggregates, "training_seeds": [42, 43, 44], "data_split_seed": 42,
        "new_training_runs": 12, "new_training_epochs": 240, "runs_verified": 15,
        "highest_mean_validation_macro_f1_case": best["case"],
        "lowest_mean_epoch20_validation_loss_case": minimum_late_loss["case"],
        "validation_loss": "Ordinary CE, label_smoothing=0, verified by checkpoint replay",
        "maximum_checkpoint_loss_replay_error": max(checkpoint_errors),
        "test_evaluated": False,
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.2})
    epochs = np.arange(1, 21)
    colors = ["#2369A8", "#D87516", "#339759", "#8955A6", "#C44654"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for (case, definition), color in zip(CASES.items(), colors):
        for ax, metric in zip(axes, ["val_loss", "val_macro_f1"]):
            values = np.array([[r[metric] for r in histories[case, seed]] for seed in [42, 43, 44]])
            mean, std = values.mean(axis=0), values.std(axis=0, ddof=1)
            ax.plot(epochs, mean, label=definition["label"], color=color)
            ax.fill_between(epochs, mean - std, mean + std, alpha=0.08, color=color)
            ax.set(xlabel="Epoch", xticks=[1, 5, 10, 15, 20])
    axes[0].set_ylabel("Validation ordinary cross-entropy")
    axes[1].set_ylabel("Validation Macro-F1")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.suptitle("Regularization: mean and sample standard deviation across 3 training seeds")
    fig.tight_layout()
    fig.savefig(output / "comparison_curves.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for ax, (case, definition) in zip(axes.flat, list(CASES.items())[1:]):
        for plotted, color in [("baseline", colors[0]), (case, "#D87516")]:
            values = np.array([[r["val_loss"] for r in histories[plotted, seed]] for seed in [42, 43, 44]])
            ax.plot(epochs, values.mean(axis=0), color=color, label=CASES[plotted]["label"])
            ax.fill_between(epochs, values.mean(axis=0) - values.std(axis=0, ddof=1),
                            values.mean(axis=0) + values.std(axis=0, ddof=1), color=color, alpha=0.1)
        ax.set(xlabel="Epoch", ylabel="Validation ordinary CE", xticks=[1, 5, 10, 15, 20])
        ax.legend(fontsize=8)
    fig.suptitle("Each candidate compared with the original full model")
    fig.tight_layout()
    fig.savefig(output / "paired_loss_curves.png", dpi=180)
    plt.close(fig)
    lines = [
        "# 标签平滑与权重衰减复验结果", "",
        "四个候选分别与原完整模型比较：标签平滑 0.05、0.1，权重衰减 0.05、0.1。"
        "每个候选使用训练种子 42、43、44，各完整训练 20 轮，共新增十二次训练、240 轮。"
        "三个原完整模型对照复用前次保存的结果。", "",
        "## 公共设置与公平比较", "",
        "所有配置复用原数据划分和训练词表，batch size 128、学习率 0.001、Dropout=0.2，"
        "完整 Transformer 为 128 维、前馈层 256 维、2 层、4 头。"
        "标签平滑组的权重衰减保持 0.01；较强衰减组不使用标签平滑。"
        "每个候选仅改变指定参数，相同种子下公共参数初始化和每轮样本顺序相同。",
        "训练损失使用指定的标签平滑系数；验证损失统一为不带平滑的普通交叉熵。"
        "额外记录 train_unsmoothed_loss，避免直接比较不同目标函数的训练损失。"
        "验证指标选模规则保持为 Macro-F1 最高，平分时选普通验证交叉熵更低的轮次。"
        "权重衰减仍作用于与原模型相同的参数集合，本次未同时改变参数分组。", "",
        "## 三个训练种子的结果", "",
        "表中 Accuracy、Macro-F1 为每次最佳轮次的指标，汇总为均值 ± 样本标准差。"
        "第 20 轮损失用于观察相同预算下的后期表现，不是最佳轮次的损失。", "",
        "| 配置 | Accuracy | Macro-F1 | 相对原模型百分点 | 第 20 轮普通验证损失 | 最佳轮次 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in aggregates:
        lines.append(f"| {row['name']} | {row['accuracy_mean'] * 100:.2f}% ± "
                     f"{row['accuracy_sample_std'] * 100:.2f}% | {row['macro_f1_mean'] * 100:.2f}% ± "
                     f"{row['macro_f1_sample_std'] * 100:.2f}% | {row['delta_macro_f1_pp']:+.2f} | "
                     f"{row['last_val_loss_mean']:.4f} | "
                     + "/".join(str(e) for e in row["best_epochs"]) + " |")
    lines += ["", "各训练种子的最佳验证 Macro-F1：", "",
              "| 种子 | 原模型 | 平滑 0.05 | 平滑 0.1 | 衰减 0.05 | 衰减 0.1 |",
              "|---:|---:|---:|---:|---:|---:|"]
    for seed in [42, 43, 44]:
        lines.append(f"| {seed} | " + " | ".join(
            f"{runs[case, seed]['validation']['macro_f1']:.2%}" for case in CASES
        ) + " |")
    lines += ["", "## 结论", "",
              f"按三训练种子平均最佳验证 Macro-F1，最高为“{best['name']}”，均值 "
              f"{best['macro_f1_mean']:.2%}，相对原模型变化 {best['delta_macro_f1_pp']:+.2f} 个百分点。",
              f"第 20 轮普通验证损失均值最低为“{minimum_late_loss['name']}”，值为 "
              f"{minimum_late_loss['last_val_loss_mean']:.4f}。",
              f"标签平滑 0.1 的第 20 轮普通验证损失相对原模型降低 "
              f"{smoothing_01['last_loss_reduction_percent']:.1f}%，但平均最佳验证 Macro-F1 "
              f"变化为 {smoothing_01['delta_macro_f1_pp']:+.2f} 个百分点。"
              "因此本次可以记录它缓解了后期损失恶化，不能记录成提高了最佳分类性能。"
              "其后期损失仍高于早期最低值，尚不能认定过拟合被完全消除。",
              "标签平滑可能改善预测概率的置信度，使普通交叉熵损失降低，但这与提高正确分类能力是两个评估维度。"
              "若验证损失改善而 Macro-F1 不提高，应据实记录该取舍，不能将曲线更平直接写成分类性能更强。",
              "这些结果来自同一验证划分及三个训练种子，未进行统计显著性检验。"
              "累积比较多个方案会产生验证集选择偏差，最终结论需在确定配置后用保留测试集独立评估一次。"
              "本次没有读取测试样本或计算测试指标，也没有覆盖原始实验结果。", "",
              "## 曲线", "", "![普通验证损失与 Macro-F1](comparison_curves.png)", "",
              "![每个候选与原模型对比](paired_loss_curves.png)", "",
              "## 复核", "",
              "已核对十五次运行的完整 20 轮日志、配置差异、数据指纹、验证行号及标签、"
              "初始化、最佳轮次和保存预测指标。另逐一加载十五份最佳权重，"
              "用普通交叉熵重新执行验证，确认标签平滑没有混入验证损失。",
              f"权重重放与已保存验证损失的最大绝对差为 {max(checkpoint_errors):.3g}。", ""]
    (output / "正则化复验结果.md").write_text("\n".join(lines), encoding="utf-8")
    print(pd.DataFrame(aggregates)[["case", "accuracy_mean", "macro_f1_mean", "macro_f1_sample_std",
                                   "delta_macro_f1_pp", "last_val_loss_mean", "best_epochs"]]
          .to_string(index=False), flush=True)
    print("PASS: all 15 checkpoints replayed with ordinary validation CE; configs, predictions and logs verified")


if __name__ == "__main__":
    main()
