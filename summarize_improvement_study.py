"""Verify and analyze the full-model improvement factorial study."""

from dataclasses import asdict, replace
import hashlib
import itertools
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from improved_model import ImprovedSentimentTransformer
from model import SentimentTransformer
from run_experiments import evaluate, metrics, seed_everything, write_json
from run_improvement_study import ROOT, SEEDS, candidates
from run_head_followup import candidates as head_candidates
from run_mean_pooling_study import data_fingerprint


NAMES = {"A": "原完整模型", "J": "位置编码缩放", "K": "注意力池化", "L": "正类加权",
         "M": "位置缩放＋注意力池化", "N": "位置缩放＋正类加权",
         "O": "注意力池化＋正类加权", "P": "三项组合",
         "Q": "位置缩放＋最大池化", "R": "位置缩放＋注意力与词汇融合"}
GROUPS = list(NAMES)


def main():
    protocol = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
    fingerprint = data_fingerprint(Path("data/prepared"))
    assert fingerprint == protocol["data_fingerprint"]
    for filename, expected in protocol["test_artifact_sha256_before_study"].items():
        assert hashlib.sha256(Path(filename).read_bytes()).hexdigest() == expected
    assert len(json.loads((ROOT / "all_results.json").read_text(encoding="utf-8"))) == 21
    assert len(json.loads((ROOT / "head_followup_results.json").read_text(encoding="utf-8"))) == 6
    torch.set_num_threads(4)
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load("data/prepared/val.npz") as val:
        x = torch.from_numpy(val["x"]).to(device)
        y = torch.from_numpy(val["y"]).to(device)
        ids = val["source_row_id"].copy()
    records, histories, rows = {}, {}, []
    for seed in SEEDS:
        expected_configs = {c.group: asdict(replace(c, seed=seed)) for c in [*candidates(), *head_candidates()]}
        for group in GROUPS:
            directory = (Path(f"results_final_ls01/seed_{seed}/A") if group == "A"
                         else ROOT / f"seed_{seed}" / group)
            run = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
            history = json.loads((directory / "history.json").read_text(encoding="utf-8"))
            assert run["data_fingerprint"] == fingerprint and not run["test_evaluated"]
            assert run["epochs_completed"] == len(history) == 20
            assert max(history, key=lambda r: (r["val_macro_f1"], -r["val_loss"]))["epoch"] == run["best_epoch"]
            config = run["config"]
            assert all(config[key] for key in ["positional", "residual", "layernorm"])
            assert config["n_heads"] == 4 and config["n_layers"] == 2
            if group != "A":
                assert config == expected_configs[group]
                assert (run["initialization_info"]["reference_common_parameter_sha256"]
                        == records["A", seed]["initial_common_parameter_sha256"])
                for key, value in records["A", seed]["config"].items():
                    if key not in ["group", "name"]:
                        assert config[key] == value
                expected_weights = [1.0, 1.5] if config["positive_class_weight"] == 1.5 else None
                assert run["training_class_weights"] == expected_weights
            with np.load(directory / "val_predictions.npz") as saved:
                np.testing.assert_array_equal(saved["source_row_id"], ids)
                np.testing.assert_array_equal(saved["y_true"], y.cpu().numpy())
                recalculated = metrics(saved["y_true"], saved["y_pred"])
                predictions = saved["y_pred"].copy()
                probabilities = saved["positive_probability"].copy()
            for key in ["accuracy", "precision", "recall", "f1", "macro_f1"]:
                assert abs(recalculated[key] - run["validation"][key]) < 1e-12
            checkpoint = torch.load(directory / "best.pt", map_location=device, weights_only=True)
            factory = SentimentTransformer if group == "A" else ImprovedSentimentTransformer
            model = factory(checkpoint["vocab_size"], **config).to(device)
            model.load_state_dict(checkpoint["model_state"])
            replay, predicted, replay_prob = evaluate(model, x, y, 128, nn.CrossEntropyLoss())
            assert abs(replay["loss"] - run["validation"]["loss"]) < 1e-6
            np.testing.assert_array_equal(predicted, predictions)
            np.testing.assert_allclose(replay_prob, probabilities, rtol=1e-5, atol=1e-6)
            records[group, seed], histories[group, seed] = run, history
            rows.append({"group": group, "name": NAMES[group], "seed": seed,
                         "position_scale": config.get("position_scale", 1.0),
                         "pooling": config.get("pooling", "mean"),
                         "positive_class_weight": config.get("positive_class_weight", 1.0),
                         "lexical_fusion": config.get("lexical_fusion", False),
                         "best_epoch": run["best_epoch"], "parameters": run["parameter_count"],
                         **{key: run["validation"][key] for key in
                            ["accuracy", "precision", "recall", "f1", "macro_f1", "loss"]},
                         "last_val_loss": history[-1]["val_loss"],
                         "last_val_macro_f1": history[-1]["val_macro_f1"]})
            print(f"VERIFIED {group}, seed={seed}, Macro-F1={replay['macro_f1']:.4f}", flush=True)
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(ROOT / "per_seed_comparison.csv", index=False, encoding="utf-8-sig")
    aggregate = []
    for group in GROUPS:
        part = per_seed[per_seed["group"] == group]
        delta = [100 * (records[group, seed]["validation"]["macro_f1"]
                        - records["A", seed]["validation"]["macro_f1"]) for seed in SEEDS]
        aggregate.append({
            "group": group, "name": NAMES[group],
            "position_scale": float(part["position_scale"].iloc[0]), "pooling": part["pooling"].iloc[0],
            "positive_class_weight": float(part["positive_class_weight"].iloc[0]),
            "lexical_fusion": bool(part["lexical_fusion"].iloc[0]),
            "parameters": int(part["parameters"].iloc[0]), "best_epochs": part["best_epoch"].tolist(),
            **{key + suffix: float(part[key].mean() if suffix == "_mean" else part[key].std(ddof=1))
               for key in ["accuracy", "precision", "recall", "f1", "macro_f1", "loss",
                           "last_val_loss", "last_val_macro_f1"]
               for suffix in ["_mean", "_sample_std"]},
            "delta_macro_f1_pp": float(np.mean(delta)), "paired_deltas_pp": delta,
        })
    pd.DataFrame(aggregate).to_csv(ROOT / "comparison.csv", index=False, encoding="utf-8-sig")
    effects = factorial_effects(per_seed[~per_seed["group"].isin(["Q", "R"])])
    write_json(ROOT / "factorial_effects.json", effects)
    best = max(aggregate, key=lambda r: (r["macro_f1_mean"], -r["loss_mean"]))
    confirmation = verify_confirmation(records, histories, x, y, ids, device)
    write_json(ROOT / "summary.json", {
        "groups": aggregate, "factorial_effects": effects,
        "selected_by_mean_validation_macro_f1": best["group"],
        "training_seeds": SEEDS, "new_training_runs": 27, "epochs_per_run": 20,
        "target_gain_pp": protocol["target_gain_macro_f1_pp"],
        "target_reached": best["delta_macro_f1_pp"] >= protocol["target_gain_macro_f1_pp"],
        "confirmation": confirmation, "total_new_runs_including_confirmation": 31,
        "new_test_evaluated": False, "old_test_artifacts_unchanged": True,
    })
    write_json(ROOT / "selected_validation_candidate.json", {
        "group": best["group"], "config_seed42": records[best["group"], 42]["config"],
        "checkpoint_seed42": str((ROOT / "seed_42" / best["group"] / "best.pt").resolve()),
        "validation_macro_f1_mean": best["macro_f1_mean"],
        "validation_macro_f1_sample_std": best["macro_f1_sample_std"],
        "new_independent_test_result_available": False,
        "five_seed_validation_comparison": confirmation["five_seed_aggregates"],
    })
    selected_output = ROOT / "selected_model"
    selected_output.mkdir(exist_ok=True)
    shutil.copy2(ROOT / "seed_42/M/best.pt", selected_output / "improved_model.pt")
    shutil.copy2(Path("data/prepared/vocab.json"), selected_output / "vocab.json")
    write_json(selected_output / "model_info.json", {
        "model_class": "ImprovedSentimentTransformer", "source_module": "improved_model.py",
        "config": records["M", 42]["config"], "epoch": records["M", 42]["best_epoch"],
        "training_seed": 42, "selection_training_seeds": SEEDS,
        "confirmation_training_seeds": [45, 46], "new_test_evaluated": False,
        "checkpoint_sha256": hashlib.sha256((selected_output / "improved_model.pt").read_bytes()).hexdigest(),
    })
    plot_results(histories, aggregate)
    write_report(aggregate, effects, confirmation)
    print(pd.DataFrame(aggregate)[["group", "accuracy_mean", "recall_mean", "macro_f1_mean",
                                   "macro_f1_sample_std", "delta_macro_f1_pp"]].to_string(index=False))
    print("Five-seed confirmation:", json.dumps(confirmation["five_seed_aggregates"], ensure_ascii=False))
    print("PASS: 34 runs, all full encoders, matched shared initialization, ordinary validation CE; old test unchanged")


def verify_confirmation(records, histories, x, y, ids, device):
    protocol = json.loads((ROOT / "confirmation_protocol.json").read_text(encoding="utf-8"))
    assert protocol["selected_group"] == "M" and protocol["confirmation_training_seeds"] == [45, 46]
    assert len(json.loads((ROOT / "confirmation_results.json").read_text(encoding="utf-8"))) == 4
    rows = []
    for seed in [45, 46]:
        for group in ["A", "M"]:
            directory = ROOT / "confirmation" / f"seed_{seed}" / group
            result = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
            history = json.loads((directory / "history.json").read_text(encoding="utf-8"))
            jsonl = [json.loads(line) for line in (directory / "history.jsonl").read_text(
                encoding="utf-8").splitlines() if line.strip()]
            assert jsonl == history
            assert len(history) == result["epochs_completed"] == 20
            assert [r["epoch"] for r in history] == list(range(1, 21))
            assert result["data_fingerprint"] == records[group, 42]["data_fingerprint"]
            expected_config = {**records[group, 42]["config"], "seed": seed}
            assert result["config"] == expected_config and not result["test_evaluated"]
            if group == "M":
                assert (result["initialization_info"]["reference_common_parameter_sha256"]
                        == records["A", seed]["initial_common_parameter_sha256"])
            best = max(history, key=lambda r: (r["val_macro_f1"], -r["val_loss"]))
            assert best["epoch"] == result["best_epoch"]
            checkpoint = torch.load(directory / "best.pt", map_location=device, weights_only=True)
            factory = SentimentTransformer if group == "A" else ImprovedSentimentTransformer
            model = factory(checkpoint["vocab_size"], **expected_config).to(device)
            model.load_state_dict(checkpoint["model_state"])
            replay, prediction, probability = evaluate(model, x, y, 128, nn.CrossEntropyLoss())
            assert abs(replay["loss"] - result["validation"]["loss"]) < 1e-6
            with np.load(directory / "val_predictions.npz") as saved:
                np.testing.assert_array_equal(saved["source_row_id"], ids)
                np.testing.assert_array_equal(saved["y_true"], y.cpu().numpy())
                np.testing.assert_array_equal(saved["y_pred"], prediction)
                np.testing.assert_allclose(saved["positive_probability"], probability, rtol=1e-5, atol=1e-6)
            for key in ["accuracy", "precision", "recall", "f1", "macro_f1"]:
                assert abs(replay[key] - result["validation"][key]) < 1e-12
            records[group, seed], histories[group, seed] = result, history
    for seed in [42, 43, 44, 45, 46]:
        for group in ["A", "M"]:
            result = records[group, seed]
            rows.append({"seed": seed, "phase": "selection" if seed < 45 else "confirmation",
                         "group": group, "best_epoch": result["best_epoch"],
                         **{k: result["validation"][k] for k in
                            ["accuracy", "precision", "recall", "f1", "macro_f1", "loss"]}})
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT / "confirmation_per_seed.csv", index=False, encoding="utf-8-sig")
    aggregates = []
    for phase, seeds in [("selection", [42, 43, 44]), ("confirmation", [45, 46]),
                         ("combined", [42, 43, 44, 45, 46])]:
        for group in ["A", "M"]:
            part = frame[(frame["seed"].isin(seeds)) & (frame["group"] == group)]
            aggregates.append({"phase": phase, "group": group, "seeds": seeds,
                               **{key + suffix: float(part[key].mean() if suffix == "_mean"
                                                      else part[key].std(ddof=1))
                                  for key in ["accuracy", "precision", "recall", "f1", "macro_f1", "loss"]
                                  for suffix in ["_mean", "_sample_std"]}})
    pd.DataFrame(aggregates).to_csv(ROOT / "confirmation_aggregate.csv", index=False, encoding="utf-8-sig")
    deltas = [100 * (records["M", seed]["validation"]["macro_f1"]
                     - records["A", seed]["validation"]["macro_f1"])
              for seed in [42, 43, 44, 45, 46]]
    confirmation = {
        "five_seed_aggregates": [r for r in aggregates if r["phase"] == "combined"],
        "phase_aggregates": aggregates,
        "paired_macro_f1_deltas_pp": deltas,
        "combined_mean_delta_pp": float(np.mean(deltas)),
        "confirmation_mean_delta_pp": float(np.mean(deltas[-2:])),
        "number_of_positive_deltas": int(np.sum(np.array(deltas) > 0)),
        "same_validation_split": True, "independent_test": False,
    }
    write_json(ROOT / "confirmation_summary.json", confirmation)
    return confirmation


def factorial_effects(per_seed):
    effects = []
    columns = ["position_scale", "pooling", "positive_class_weight"]
    for factor, before, after in [("position_scale", 1.0, 0.1), ("pooling", "mean", "attention"),
                                  ("positive_class_weight", 1.0, 1.5)]:
        others = [key for key in columns if key != factor]
        differences = []
        for _, part in per_seed.groupby(["seed", *others], sort=False):
            left = part[part[factor] == before].iloc[0]
            right = part[part[factor] == after].iloc[0]
            differences.append(100 * (right["macro_f1"] - left["macro_f1"]))
        assert len(differences) == 12
        effects.append({"factor": factor, "from": before, "to": after,
                        "mean_paired_macro_f1_difference_pp": float(np.mean(differences)),
                        "sample_std_pp": float(np.std(differences, ddof=1)),
                        "paired_differences_pp": differences})
    return effects


def plot_results(histories, aggregate):
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.2})
    epochs = np.arange(1, 21)
    colors = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for index, group in enumerate(GROUPS):
        for ax, metric in zip(axes, ["val_loss", "val_macro_f1"]):
            values = np.array([[r[metric] for r in histories[group, seed]] for seed in SEEDS])
            mean, std = values.mean(axis=0), values.std(axis=0, ddof=1)
            ax.plot(epochs, mean, color=colors(index), label=group)
            ax.fill_between(epochs, mean - std, mean + std, color=colors(index), alpha=0.06)
            ax.set(xlabel="Epoch", xticks=[1, 5, 10, 15, 20])
            ax.legend(ncol=4, fontsize=8)
    axes[0].set_ylabel("Validation ordinary cross-entropy")
    axes[1].set_ylabel("Validation Macro-F1")
    fig.suptitle("Full Transformer improvement study: mean and sample SD over 3 seeds")
    fig.tight_layout()
    fig.savefig(ROOT / "all_curves.png", dpi=180)
    plt.close(fig)
    best = max(aggregate, key=lambda r: (r["macro_f1_mean"], -r["loss_mean"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for group, color, label in [("A", "#2369A8", "Original A"),
                                (best["group"], "#D87516", f"Candidate {best['group']}")]:
        for ax, metric in zip(axes, ["val_loss", "val_macro_f1"]):
            values = np.array([[r[metric] for r in histories[group, seed]] for seed in SEEDS])
            mean, std = values.mean(axis=0), values.std(axis=0, ddof=1)
            ax.plot(epochs, mean, color=color, label=label)
            ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.1)
            ax.set(xlabel="Epoch", xticks=[1, 5, 10, 15, 20])
            ax.legend()
    axes[0].set_ylabel("Validation ordinary cross-entropy")
    axes[1].set_ylabel("Validation Macro-F1")
    fig.suptitle("Original versus highest mean validation Macro-F1 candidate")
    fig.tight_layout()
    fig.savefig(ROOT / "selected_comparison.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, metric, label in zip(axes, ["macro_f1", "recall"], ["Macro-F1", "Positive-class recall"]):
        means = [row[metric + "_mean"] for row in aggregate]
        errors = [row[metric + "_sample_std"] for row in aggregate]
        ax.bar(GROUPS, means, yerr=errors, capsize=3, color="#497DA3")
        ax.set(xlabel="Configuration", ylabel=f"Validation {label}", ylim=(0, 1))
        for index, (mean, error) in enumerate(zip(means, errors)):
            ax.text(index, mean + error + 0.012, f"{mean:.1%}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "metrics_comparison.png", dpi=180)
    plt.close(fig)


def write_report(aggregate, effects, confirmation):
    best = max(aggregate, key=lambda r: (r["macro_f1_mean"], -r["loss_mean"]))
    baseline = aggregate[0]
    gain = best["delta_macro_f1_pp"]
    lines = [
        "# 完整 Transformer 改进实验", "",
        f"本轮最高三训练种子平均验证 Macro-F1 为 {best['macro_f1_mean']:.2%} ± "
        f"{best['macro_f1_sample_std']:.2%}，来自 {best['group']} 组（{best['name']}），"
        f"相对原完整 A 组变化 {gain:+.2f} 个百分点。",
        "本轮保留完整 Transformer 的位置编码、多头注意力、残差、LayerNorm、前馈网络，"
        "没有通过删除课程要求的模块或替换成简单模型取得结果。"
        "所有新结果均为验证结果，上一版独立测试结果保留，新版尚无新的独立测试评估。", "",
        "## 问题与三项改动", "",
        "原完整模型在固定验证划分上的 Macro-F1 均值为 88.57%，正类召回率约 80.45%。"
        "无位置编码和简单均值池化模型的整体表现接近或略高，因此本轮检查保留完整结构时能否改进词义与位置表示的配合、句子聚合和类别平衡。",
        "初始化诊断中，缩放后的词嵌入 RMS 为 0.2261，正弦位置编码 RMS 为 0.7071，比例约 3.13。"
        "这只是尺度差异的测量，不能仅凭比例断定原模型存在错误或该差异一定导致性能下降。",
        "三项候选改动为：", "",
        "1. 位置编码缩放：x = sqrt(d_model) × Embedding + alpha × PE，比较 alpha=1.0 与 0.1。"
        "保持 alpha 为正值，位置编码矩阵和所有编码器组件仍保留。",
        "2. 可学习注意力池化：用一个 128 维线性打分向量计算各词权重，经 PAD 屏蔽和 Softmax 后加权汇总。"
        "新增 128 个参数，初始打分为 0，因此起始权重在真实词元上均匀，随后学习词元重要性。",
        "3. 正类加权：训练交叉熵使用类别权重 [1.0, 1.5]，原配置为不加权。"
        "标签平滑始终为 0.1；验证损失仍为不加权、不带平滑的普通交叉熵。", "",
        "## 对照设计", "",
        "采用三个二值因素的完整 2×2×2 组合，包含原 A 组和七个新配置。"
        "每个新配置使用训练种子 42、43、44，各训练完整 20 轮，第一轮新增二十一次训练。"
        "除三项指定因素外，数据划分、训练词表、batch size 128、学习率 0.001、Dropout=0.2、"
        "AdamW 权重衰减 0.01、128 维、两层、四头和梯度裁剪 1.0 均保持一致。",
        "所有原始公共参数在同一训练种子下初始化相同。注意力池化新增参数以均匀池化开始，"
        "已验证初始输出等价、PAD 不参与加权、权重归一化、梯度有限，以及所有必要编码器模块仍存在。",
        "协议在读取新试验指标前保存，预设选择最高三种子平均最佳验证 Macro-F1，平分时选择平均验证损失更低的配置。"
        "每次运行自身仍按最佳验证 Macro-F1 选轮次，平分时选择普通验证损失更低的轮次。"
        "预先设定的参考提升目标为 0.5 个百分点，不代表预先保证能实现该收益。", "",
        "第一轮完成后，最高配置为 M（位置缩放和注意力池化），平均最佳验证 Macro-F1 为 88.95%，"
        "相对原模型提高约 0.38 个百分点，但未达到参考目标且逐种子方向不完全一致。"
        "据此固定第二轮两个分类头候选：Q 为位置系数 0.1 的最大池化，R 在位置系数 0.1 与注意力池化基础上增加词汇分支。"
        "每个候选再运行三个种子，共新增六次训练。两轮共二十七次新训练，原三次 A 作为对照。",
        "词汇分支直接对原始词嵌入做忽略 PAD 的均值池化，用独立线性层输出 logits，"
        "再通过可学习的标量门 sigmoid(g) 与完整编码器的 logits 融合。"
        "起始门值为 0.5，词汇分类层从原分类层的相同随机初值开始，未使用简单模型的已训练权重。"
        "这样可以在保留完整编码器的同时，让模型学习如何结合词汇信号与上下文信号。", "",
        "## 三训练种子结果", "",
        "Precision、Recall、F1 以 label=1 为正类；数值为三个训练种子各自最佳轮次指标的均值 ± 样本标准差。", "",
        "| 组别 | 位置系数 | 池化 | 词汇融合 | 正类权重 | Accuracy | Precision | Recall | F1 | Macro-F1 | 相对 A 百分点 |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate:
        values = [f"{row[key + '_mean'] * 100:.2f}% ± {row[key + '_sample_std'] * 100:.2f}%"
                  for key in ["accuracy", "precision", "recall", "f1", "macro_f1"]]
        lines.append(f"| {row['group']} | {row['position_scale']} | {row['pooling']} | "
                     f"{'是' if row['lexical_fusion'] else '否'} | {row['positive_class_weight']} | " + " | ".join(values)
                     + f" | {row['delta_macro_f1_pp']:+.2f} |")
    lines += ["", "| 组别 | 名称 | 三个种子的最佳轮次 | 相对 A 的逐种子 Macro-F1 差值 百分点 |",
              "|---|---|---|---|"]
    for row in aggregate:
        lines.append(f"| {row['group']} | {row['name']} | " + "/".join(map(str, row["best_epochs"]))
                     + " | " + "、".join(f"{v:+.2f}" for v in row["paired_deltas_pp"]) + " |")
    lines += ["", "## 单因素在其他组合上的平均变化", "",
              "以下只使用第一轮 A、J 至 P 的完整因子设计。每个因素在其他两个因素的四个组合、三个训练种子上形成十二个配对差值，"
              "下表为其均值与样本标准差。它们共享验证集，不是十二次独立测试。", "",
              "| 因素 | 变化 | 平均 Macro-F1 差值 百分点 | 配对差值标准差 |", "|---|---|---:|---:|"]
    for effect in effects:
        lines.append(f"| {effect['factor']} | {effect['from']} → {effect['to']} | "
                     f"{effect['mean_paired_macro_f1_difference_pp']:+.2f} | {effect['sample_std_pp']:.2f} |")
    recall_gain = 100 * (best["recall_mean"] - baseline["recall_mean"])
    accuracy_gain = 100 * (best["accuracy_mean"] - baseline["accuracy_mean"])
    lines += ["", "## 锁定候选后的新增训练种子复验", "",
              "在前三种子选出 M 后，固定配置，不继续增加候选，用新增种子 45、46 分别训练 M 与原 A。"
              "这两次是新增训练随机性的确认，不是独立的数据划分或新的测试集。"
              "新增四次训练，使本轮合计三十一次新训练。", "",
              "| 阶段 | 模型 | Accuracy 均值 ± 标准差 | 正类 Recall | Macro-F1 均值 ± 标准差 |",
              "|---|---|---:|---:|---:|"]
    phase_names = {"selection": "筛选种子 42/43/44", "confirmation": "确认种子 45/46", "combined": "全部五个训练种子"}
    for row in confirmation["phase_aggregates"]:
        lines.append(f"| {phase_names[row['phase']]} | {row['group']} | "
                     f"{row['accuracy_mean'] * 100:.2f}% ± {row['accuracy_sample_std'] * 100:.2f}% | "
                     f"{row['recall_mean']:.2%} | {row['macro_f1_mean'] * 100:.2f}% ± "
                     f"{row['macro_f1_sample_std'] * 100:.2f}% |")
    lines += ["", f"五个训练种子中，M 有 {confirmation['number_of_positive_deltas']}/5 次高于原 A，"
              f"平均 Macro-F1 差值 {confirmation['combined_mean_delta_pp']:+.2f} 个百分点；"
              f"只看新增两个确认种子，平均差值为 {confirmation['confirmation_mean_delta_pp']:+.2f} 个百分点。",
              "五种子的逐一差值为 " + "、".join(f"{v:+.2f}" for v in confirmation["paired_macro_f1_deltas_pp"])
              + " 个百分点。改善幅度有限，并非所有种子都提高；未做显著性检验。", "",
              "## 当前结论与范围", "",
              f"最高平均验证配置为 {best['group']}。相对 A，Macro-F1 变化 {gain:+.2f} 个百分点，"
              f"Accuracy 变化 {accuracy_gain:+.2f} 个百分点，正类 Recall 变化 {recall_gain:+.2f} 个百分点。",
              ("本轮达到预先设定的 0.5 个百分点验证提升参考目标。" if gain >= 0.5
               else "本轮尚未达到预先设定的 0.5 个百分点验证提升参考目标，不能将较小变化夸大为显著提升。"),
              "应同时检查逐种子变化和标准差，不能仅凭某个配置的单次最高结果作结论。"
              "组合改动存在交互作用，三项同时加入未必优于单独使用某项。",
              "这些比较依赖同一验证划分，并经过多轮开发选择，因此存在验证选择偏差。"
              "没有进行统计显著性检验，也没有将旧测试集重新用于新模型比较。",
              "上一版完整模型的独立测试 Accuracy 88.73%、Macro-F1 87.14% 仅属于原锁定权重，"
              "不能用作本轮新版的测试结果。本轮仅支持验证表现的改进结论；新的独立泛化结论需要另行获取未参与开发的数据。", "",
              "## 图表", "", "![全部配置的验证曲线](all_curves.png)", "",
              "![最高平均配置与原模型](selected_comparison.png)", "",
              "![Macro-F1 与正类召回](metrics_comparison.png)", "",
              "## 文件与复核", "",
              "protocol.json 为预先固定的因素、候选和选择规则；comparison.csv、per_seed_comparison.csv 为前三种子全部指标；"
              "factorial_effects.json 为因素平均变化；selected_validation_candidate.json 为最高验证配置及权重路径。",
              "confirmation_per_seed.csv、confirmation_aggregate.csv、confirmation_summary.json 单独报告新增确认种子和五种子汇总。"
              "selected_model 文件夹提供种子 42 的 M 组权重及词表，仍为尚无新版独立测试分数的验证候选。",
              "已复核三十四次运行的完整日志、配置、共享初始化、数据行号、保存预测指标，"
              "并逐一加载权重使用普通验证交叉熵重放。旧模型代码与独立测试锁定文件、测试指标均保留。", "",
              "## 方法参考", "",
              "- [PyTorch CrossEntropyLoss 类别权重与标签平滑](https://docs.pytorch.org/docs/2.7/generated/torch.nn.CrossEntropyLoss.html)",
              "- [注意力聚合的相关研究](https://aclanthology.org/N16-1174/)；本轮使用简化的单层线性词元打分，不是该论文完整层级模型的复现。", ""]
    (ROOT / "完整模型改进结果.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
