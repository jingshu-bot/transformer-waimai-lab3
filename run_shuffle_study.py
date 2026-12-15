"""Fixed-checkpoint validation word-order sensitivity, with matched perturbations."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from diagnostic_protocol import ROOT, SHUFFLE_SEEDS, TRAINING_SEEDS, ensure_protocol, verify_test_unchanged
from mean_pooling_baseline import MeanPoolingBaseline
from model import SentimentTransformer
from run_experiments import evaluate, metrics, seed_everything, write_json


NAMES = {"A": "完整 Transformer", "E": "无位置编码 Transformer", "I": "简单均值池化模型"}


def shuffled_inputs(original, seed):
    rng = np.random.default_rng(seed)
    shuffled, plan = original.copy(), np.tile(np.arange(original.shape[1]), (len(original), 1))
    for index, row in enumerate(original):
        positions = np.flatnonzero(row != 0)
        permutation = rng.permutation(positions)
        shuffled[index, positions] = row[permutation]
        plan[index, positions] = permutation
        np.testing.assert_array_equal(np.sort(row[row != 0]), np.sort(shuffled[index][row != 0]))
    np.testing.assert_array_equal(shuffled == 0, original == 0)
    np.testing.assert_array_equal(np.take_along_axis(original, plan, axis=1), shuffled)
    return shuffled, plan


def main():
    protocol = ensure_protocol()
    output = ROOT / "shuffle"
    output.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load("data/prepared/val.npz") as val:
        original = val["x"].copy()
        labels, source_rows = val["y"].copy(), val["source_row_id"].copy()
    variants, plans = {}, {}
    for seed in SHUFFLE_SEEDS:
        variants[seed], plans[seed] = shuffled_inputs(original, seed)
    np.savez_compressed(output / "permutation_plans.npz", source_row_id=source_rows,
                        **{f"shuffle_{seed}": plan for seed, plan in plans.items()})
    rows = []
    for training_seed in TRAINING_SEEDS:
        for group in ["A", "E", "I"]:
            source = (Path(f"results_mean_pooling_study/seed_{training_seed}/I") if group == "I"
                      else Path(f"results_final_ls01/seed_{training_seed}/{group}"))
            run = json.loads((source / "metrics.json").read_text(encoding="utf-8"))
            assert run["data_fingerprint"] == protocol["data_fingerprint"]
            checkpoint = torch.load(source / "best.pt", map_location=device, weights_only=True)
            factory = MeanPoolingBaseline if group == "I" else SentimentTransformer
            model = factory(checkpoint["vocab_size"], **checkpoint["config"]).to(device)
            model.load_state_dict(checkpoint["model_state"])
            y = torch.from_numpy(labels).to(device)
            baseline, original_pred, original_prob = evaluate(
                model, torch.from_numpy(original).to(device), y, 128, nn.CrossEntropyLoss()
            )
            assert abs(baseline["macro_f1"] - run["validation"]["macro_f1"]) < 1e-12
            assert abs(baseline["loss"] - run["validation"]["loss"]) < 1e-6
            with np.load(source / "val_predictions.npz") as saved:
                np.testing.assert_array_equal(saved["source_row_id"], source_rows)
                np.testing.assert_array_equal(saved["y_true"], labels)
                np.testing.assert_array_equal(saved["y_pred"], original_pred)
            directory = output / f"seed_{training_seed}" / group
            directory.mkdir(parents=True, exist_ok=True)
            prediction_data = {"source_row_id": source_rows, "y_true": labels,
                               "original_pred": original_pred, "original_prob": original_prob}
            for shuffle_seed in SHUFFLE_SEEDS:
                scores, predicted, probability = evaluate(
                    model, torch.from_numpy(variants[shuffle_seed]).to(device), y, 128,
                    nn.CrossEntropyLoss(),
                )
                abs_change = np.abs(probability - original_prob)
                if group in ["E", "I"]:
                    np.testing.assert_array_equal(predicted, original_pred)
                    np.testing.assert_allclose(probability, original_prob, rtol=2e-5, atol=2e-6)
                rows.append({
                    "group": group, "training_seed": training_seed, "shuffle_seed": shuffle_seed,
                    "original_accuracy": baseline["accuracy"], "original_macro_f1": baseline["macro_f1"],
                    "original_loss": baseline["loss"], "shuffled_accuracy": scores["accuracy"],
                    "shuffled_macro_f1": scores["macro_f1"], "shuffled_loss": scores["loss"],
                    "macro_f1_change_pp": 100 * (scores["macro_f1"] - baseline["macro_f1"]),
                    "accuracy_change_pp": 100 * (scores["accuracy"] - baseline["accuracy"]),
                    "prediction_agreement": float(np.mean(predicted == original_pred)),
                    "changed_predictions": int(np.sum(predicted != original_pred)),
                    "mean_absolute_positive_probability_change": float(np.mean(abs_change)),
                    "max_absolute_positive_probability_change": float(np.max(abs_change)),
                    "original_correct_became_wrong": int(np.sum((original_pred == labels) & (predicted != labels))),
                    "original_wrong_became_correct": int(np.sum((original_pred != labels) & (predicted == labels))),
                })
                prediction_data[f"shuffle_{shuffle_seed}_pred"] = predicted
                prediction_data[f"shuffle_{shuffle_seed}_prob"] = probability
            np.savez_compressed(directory / "predictions.npz", **prediction_data)
            print(f"SHUFFLE DONE: {group}, training seed={training_seed}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "per_shuffle_metrics.csv", index=False, encoding="utf-8-sig")
    # Average the five permutations first; independent training seeds remain the unit of reporting SD.
    per_training = frame.groupby(["group", "training_seed"], sort=False).mean(numeric_only=True).reset_index()
    per_training = per_training.drop(columns="shuffle_seed")
    per_training.to_csv(output / "per_training_seed.csv", index=False, encoding="utf-8-sig")
    aggregate = []
    for group in ["A", "E", "I"]:
        part = per_training[per_training["group"] == group]
        aggregate.append({"group": group, "name": NAMES[group],
                          **{key + suffix: float(part[key].mean() if suffix == "_mean" else part[key].std(ddof=1))
                             for key in ["original_accuracy", "original_macro_f1", "original_loss",
                                         "shuffled_accuracy", "shuffled_macro_f1", "shuffled_loss",
                                         "macro_f1_change_pp", "prediction_agreement", "changed_predictions",
                                         "mean_absolute_positive_probability_change"]
                             for suffix in ["_mean", "_sample_std"]},
                          "max_probability_change": float(frame[frame["group"] == group][
                              "max_absolute_positive_probability_change"].max())})
    pd.DataFrame(aggregate).to_csv(output / "comparison.csv", index=False, encoding="utf-8-sig")
    verify_test_unchanged(protocol)
    write_json(output / "summary.json", {"groups": aggregate, "training_seeds": TRAINING_SEEDS,
                                         "shuffle_seeds": SHUFFLE_SEEDS, "new_training_runs": 0,
                                         "checkpoints": 9, "perturbed_evaluations": 45,
                                         "test_evaluated": False, "old_test_unchanged": True})
    plot_and_report(aggregate)
    print(pd.DataFrame(aggregate)[["group", "original_macro_f1_mean", "shuffled_macro_f1_mean",
                                   "macro_f1_change_pp_mean", "prediction_agreement_mean",
                                   "mean_absolute_positive_probability_change_mean"]].to_string(index=False))
    print("PASS: same visible token multisets/PAD; original metrics; E/I invariance; test unchanged")


def plot_and_report(aggregate):
    output = ROOT / "shuffle"
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.2})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    positions = np.arange(3)
    for offset, prefix, label, color in [(-0.18, "original", "Original order", "#2369A8"),
                                         (0.18, "shuffled", "Shuffled order", "#D87516")]:
        means = [r[prefix + "_macro_f1_mean"] for r in aggregate]
        errors = [r[prefix + "_macro_f1_sample_std"] for r in aggregate]
        axes[0].bar(positions + offset, means, 0.34, yerr=errors, capsize=3, label=label, color=color)
    axes[0].set(xticks=positions, xticklabels=["A: full", "E: no position", "I: mean classifier"],
                ylabel="Validation Macro-F1", ylim=(0, 1))
    axes[0].legend(fontsize=8)
    changes = [100 * r["mean_absolute_positive_probability_change_mean"] for r in aggregate]
    axes[1].bar(positions, changes, color="#497DA3")
    axes[1].set(xticks=positions, xticklabels=["A", "E", "I"],
                ylabel="Mean absolute P(positive) change (percentage points)")
    for index, value in enumerate(changes):
        axes[1].text(index, value + max(changes + [0.01]) * 0.02, f"{value:.3f}", ha="center")
    fig.suptitle("Order sensitivity: five permutations per checkpoint, three training seeds")
    fig.tight_layout()
    fig.savefig(output / "shuffle_comparison.png", dpi=180)
    plt.close(fig)
    a = aggregate[0]
    lines = ["# 验证集打乱词序实验", "",
             "本实验固定已有 A、E、I 的最佳权重，不重新训练、选轮次或调阈值。"
             "每组使用训练种子 42、43、44，每份权重评估五个固定随机排列。",
             "先保留原先已经截断的 40 词元输入，再仅打乱非 PAD 的词编号。"
             "每条评论可见词元的多重集合、长度及 PAD 位置完全不变，同一排列方案用于全部模型。", "",
             "原标签仅作为与原输入一致的参考标签；随机排列可能破坏句子含义，因此这是模型敏感性诊断，"
             "不能将扰动后分数直接当作正常中文评论的泛化指标。", "",
             "## 结果", "",
             "先对每份权重的五次排列求平均，再对三个训练种子求均值与样本标准差。"
             "同一验证集的多次排列不是十五份独立数据集。", "",
             "| 模型 | 原词序 Macro-F1 | 打乱后 Macro-F1 | 变化 百分点 | 预测一致率 | 平均正类概率绝对变化 百分点 |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in aggregate:
        lines.append(f"| {r['group']} {r['name']} | {r['original_macro_f1_mean']:.2%} | "
                     f"{r['shuffled_macro_f1_mean'] * 100:.2f}% ± {r['shuffled_macro_f1_sample_std'] * 100:.2f}% | "
                     f"{r['macro_f1_change_pp_mean']:+.2f} | {r['prediction_agreement_mean']:.2%} | "
                     f"{r['mean_absolute_positive_probability_change_mean'] * 100:.4f} |")
    lines += ["", "## 能支持什么判断", "",
              f"A 组平均 Macro-F1 变化 {a['macro_f1_change_pp_mean']:+.2f} 个百分点，"
              f"预测一致率 {a['prediction_agreement_mean']:.2%}，正类概率平均绝对变化 "
              f"{a['mean_absolute_positive_probability_change_mean'] * 100:.2f} 个百分点。",
              "应同时看分类分数和逐样本概率变化：整体分数接近可能来自错误互相抵消，"
              "并不等于每条预测都未变化。若概率和分类都几乎不变，才更支持当前模型对词序依赖较弱。",
              "E 不含位置编码且最终采用均值池化，I 直接对词嵌入均值池化。"
              "二者在固定可见词元排列下应具有置换不变性，本次作为实现检查；"
              "该不变性本身不能证明 A 的词序作用大小。",
              "本实验只检查已有模型对输入顺序的敏感性，不能单独证明其是否理解否定范围或转折语义，"
              "也没有检验在打乱词序数据上重新训练后的效果。", "",
              "## 图与文件", "", "![打乱词序对比](shuffle_comparison.png)", "",
              "per_shuffle_metrics.csv 保留 45 次扰动评估的分类指标、一致率及概率变化；"
              "per_training_seed.csv 为先按排列平均的种子结果；permutation_plans.npz 保存全部排列。",
              "已核对九份原始权重的验证结果、行号、标签与保存预测，"
              "验证所有输入的可见词元集合和 PAD 不变，E、I 的类别预测相同且概率在浮点容差内一致。"
              "没有读取测试样本或执行测试推理，旧测试结果文件哈希保持一致。", ""]
    (output / "词序扰动结果.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
