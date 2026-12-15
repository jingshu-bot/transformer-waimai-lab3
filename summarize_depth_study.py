"""Verify the depth/component interaction and compute fixed-checkpoint gradient probes."""

from dataclasses import asdict, replace
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from diagnostic_protocol import ROOT, TRAINING_SEEDS, ensure_protocol, verify_test_unchanged
from model import SentimentTransformer
from run_experiments import configurations, evaluate, metrics, seed_everything, write_json


OUTPUT = ROOT / "depth"
GROUPS = ["A", "G", "H"]
NAMES = {"A": "完整模型", "G": "去掉残差", "H": "去掉 LayerNorm"}


def gradient_probe(model, x_train, y_train):
    """One fixed 512-row train-objective gradient; eval mode, no update or clipping."""
    model.eval()
    model.zero_grad(set_to_none=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    total = 512
    for start in range(0, total, 128):
        loss = criterion(model(x_train[start:start + 128]), y_train[start:start + 128])
        (loss * (128 / total)).backward()
    components = {"embedding": [], "classifier": []}
    global_sq = 0.0
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        assert torch.isfinite(parameter.grad).all()
        norm_sq = float(torch.sum(parameter.grad.detach().double() ** 2).cpu())
        global_sq += norm_sq
        component = ("embedding" if name.startswith("embedding.") else
                     "classifier" if name.startswith("classifier.") else
                     ".".join(name.split(".")[:2]) if name.startswith("blocks.") else name)
        components.setdefault(component, []).append((norm_sq, parameter.numel()))
    rows = [{"component": "all", "gradient_l2_norm": math.sqrt(global_sq),
             "parameter_count": sum(p.numel() for p in model.parameters())}]
    for name, values in components.items():
        if values:
            rows.append({"component": name, "gradient_l2_norm": math.sqrt(sum(v[0] for v in values)),
                         "parameter_count": sum(v[1] for v in values)})
    for row in rows:
        row["gradient_rms_per_parameter"] = row["gradient_l2_norm"] / math.sqrt(row["parameter_count"])
    model.zero_grad(set_to_none=True)
    return rows


def main():
    protocol = ensure_protocol()
    assert len(json.loads((OUTPUT / "all_results.json").read_text(encoding="utf-8"))) == 9
    torch.set_num_threads(4)
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load("data/prepared/val.npz") as val, np.load("data/prepared/train.npz") as train:
        x_val = torch.from_numpy(val["x"]).to(device)
        y_val = torch.from_numpy(val["y"]).to(device)
        source_rows = val["source_row_id"].copy()
        x_train = torch.from_numpy(train["x"][:512]).to(device)
        y_train = torch.from_numpy(train["y"][:512]).to(device)
        probe_ids = train["source_row_id"][:512].copy()
    np.save(OUTPUT / "gradient_probe_train_row_ids.npy", probe_ids)
    records, histories, rows, probe_rows = {}, {}, [], []
    base_configs = {c.group: c for c in configurations() if c.group in GROUPS}
    for depth in [2, 4]:
        for seed in TRAINING_SEEDS:
            for group in GROUPS:
                directory = (Path(f"results_final_ls01/seed_{seed}/{group}") if depth == 2
                             else OUTPUT / f"seed_{seed}" / group)
                run = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
                history = json.loads((directory / "history.json").read_text(encoding="utf-8"))
                expected = asdict(replace(base_configs[group], seed=seed, n_layers=depth, label_smoothing=0.1))
                assert run["config"] == expected and run["data_fingerprint"] == protocol["data_fingerprint"]
                assert run["epochs_completed"] == len(history) == 20 and not run["test_evaluated"]
                assert [r["epoch"] for r in history] == list(range(1, 21))
                assert [json.loads(line) for line in (directory / "history.jsonl").read_text(
                    encoding="utf-8").splitlines() if line.strip()] == history
                best = max(history, key=lambda r: (r["val_macro_f1"], -r["val_loss"]))
                assert best["epoch"] == run["best_epoch"]
                if group != "A":
                    assert (run["initial_common_parameter_sha256"]
                            == records[depth, seed, "A"]["initial_common_parameter_sha256"])
                if depth == 4:
                    assert all("preclip_gradient_norm_mean" in r for r in history)
                    assert all(0 <= r["gradient_clipped_fraction"] <= 1 for r in history)
                checkpoint = torch.load(directory / "best.pt", map_location=device, weights_only=True)
                assert checkpoint["config"] == expected and checkpoint["epoch"] == run["best_epoch"]
                model = SentimentTransformer(checkpoint["vocab_size"], **expected).to(device)
                model.load_state_dict(checkpoint["model_state"])
                assert len(model.blocks) == depth
                assert all(block.residual == expected["residual"] for block in model.blocks)
                assert all(isinstance(block.norm1, nn.LayerNorm) == expected["layernorm"] for block in model.blocks)
                replay, prediction, probability = evaluate(model, x_val, y_val, 128, nn.CrossEntropyLoss())
                assert abs(replay["loss"] - run["validation"]["loss"]) < 1e-6
                with np.load(directory / "val_predictions.npz") as saved:
                    np.testing.assert_array_equal(saved["source_row_id"], source_rows)
                    np.testing.assert_array_equal(saved["y_true"], y_val.cpu().numpy())
                    np.testing.assert_array_equal(saved["y_pred"], prediction)
                    np.testing.assert_allclose(saved["positive_probability"], probability, rtol=1e-5, atol=1e-6)
                    recomputed = metrics(saved["y_true"], saved["y_pred"])
                for key in ["accuracy", "precision", "recall", "f1", "macro_f1"]:
                    assert abs(recomputed[key] - run["validation"][key]) < 1e-12
                for row in gradient_probe(model, x_train, y_train):
                    probe_rows.append({"depth": depth, "group": group, "seed": seed,
                                       "checkpoint_epoch": run["best_epoch"], **row})
                records[depth, seed, group], histories[depth, seed, group] = run, history
                rows.append({
                    "depth": depth, "group": group, "name": NAMES[group], "seed": seed,
                    "best_epoch": run["best_epoch"], "parameters": run["parameter_count"],
                    **{key: run["validation"][key] for key in
                       ["accuracy", "precision", "recall", "f1", "macro_f1", "loss"]},
                    "first_train_objective": history[0]["train_loss"],
                    "last_train_objective": history[-1]["train_loss"],
                    "last_train_ordinary_loss": history[-1]["train_unsmoothed_loss"],
                    "last_val_loss": history[-1]["val_loss"],
                    "last_val_macro_f1": history[-1]["val_macro_f1"],
                    "epoch_end_updates_when_epoch_mean_objective_le_035": next(
                        (r["epoch"] * 75 for r in history if r["train_loss"] <= 0.35), np.nan),
                    "epoch1_gradient_l2_mean": history[0].get("preclip_gradient_norm_mean", np.nan),
                    "training_gradient_l2_mean": (float(np.mean([r["preclip_gradient_norm_mean"] for r in history]))
                                                  if depth == 4 else np.nan),
                    "training_clipped_fraction": (float(np.mean([r["gradient_clipped_fraction"] for r in history]))
                                                  if depth == 4 else np.nan),
                    "source_directory": str(directory),
                })
                print(f"VERIFIED depth={depth} group={group} seed={seed}, "
                      f"Macro-F1={replay['macro_f1']:.4f}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT / "per_seed_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(probe_rows).to_csv(OUTPUT / "checkpoint_gradient_probes.csv", index=False, encoding="utf-8-sig")
    aggregates = []
    for depth in [2, 4]:
        for group in GROUPS:
            part = frame[(frame["depth"] == depth) & (frame["group"] == group)]
            delta = [100 * (records[depth, seed, group]["validation"]["macro_f1"]
                            - records[depth, seed, "A"]["validation"]["macro_f1"]) for seed in TRAINING_SEEDS]
            aggregates.append({
                "depth": depth, "group": group, "name": NAMES[group],
                "parameters": int(part["parameters"].iloc[0]), "best_epochs": part["best_epoch"].tolist(),
                **{key + suffix: float(part[key].mean() if suffix == "_mean" else part[key].std(ddof=1))
                   for key in ["accuracy", "precision", "recall", "f1", "macro_f1", "loss",
                               "first_train_objective", "last_train_objective", "last_train_ordinary_loss",
                               "last_val_loss", "last_val_macro_f1"]
                   for suffix in ["_mean", "_sample_std"]},
                "delta_vs_same_depth_A_pp": float(np.mean(delta)), "paired_deltas_pp": delta,
                "epoch1_gradient_l2_mean": (float(part["epoch1_gradient_l2_mean"].mean()) if depth == 4 else None),
                "training_gradient_l2_mean": (float(part["training_gradient_l2_mean"].mean()) if depth == 4 else None),
                "training_clipped_fraction": (float(part["training_clipped_fraction"].mean()) if depth == 4 else None),
            })
    pd.DataFrame(aggregates).to_csv(OUTPUT / "comparison.csv", index=False, encoding="utf-8-sig")
    interactions = []
    for group in ["G", "H"]:
        per_seed = []
        for seed in TRAINING_SEEDS:
            difference = lambda depth: 100 * (records[depth, seed, group]["validation"]["macro_f1"]
                                             - records[depth, seed, "A"]["validation"]["macro_f1"])
            per_seed.append(difference(4) - difference(2))
        interactions.append({"group": group, "change_of_ablation_delta_4layers_minus_2layers_pp":
                             float(np.mean(per_seed)), "paired_interactions_pp": per_seed,
                             "sample_std_pp": float(np.std(per_seed, ddof=1))})
    verify_test_unchanged(protocol)
    write_json(OUTPUT / "summary.json", {
        "groups": aggregates, "interactions": interactions, "training_seeds": TRAINING_SEEDS,
        "depths": [2, 4], "new_training_runs": 9, "reused_two_layer_runs": 9,
        "new_train_epochs": 180, "test_evaluated": False, "old_test_unchanged": True,
        "checkpoint_gradient_probe": {"sample_count": 512, "mode": "eval", "label_smoothing": 0.1,
                                      "clipping": False, "model_update": False,
                                      "not_historical_training_gradients": True},
    })
    plot_and_report(aggregates, interactions, histories, frame)
    print(pd.DataFrame(aggregates)[["depth", "group", "macro_f1_mean", "macro_f1_sample_std",
                                    "delta_vs_same_depth_A_pp", "last_train_objective_mean",
                                    "epoch1_gradient_l2_mean"]].to_string(index=False))
    print("PASS: 18 model checkpoints, configs, initialization, ordinary validation CE and finite gradient probes")


def plot_and_report(aggregates, interactions, histories, frame):
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.2})
    labels = {"A": "Full model", "G": "No residual", "H": "No LayerNorm"}
    colors = {"A": "#2369A8", "G": "#D87516", "H": "#339759"}
    epochs = np.arange(1, 21)
    lookup = {(row["depth"], row["group"]): row for row in aggregates}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for depth, offset, color in [(2, -0.18, "#2369A8"), (4, 0.18, "#D87516")]:
        values = [lookup[depth, group]["macro_f1_mean"] for group in GROUPS]
        errors = [lookup[depth, group]["macro_f1_sample_std"] for group in GROUPS]
        positions = np.arange(3) + offset
        axes[0].bar(positions, values, 0.34, yerr=errors, capsize=3, color=color, label=f"{depth} layers")
        for pos, value, error in zip(positions, values, errors):
            axes[0].text(pos, value + error + 0.012, f"{value:.2%}", ha="center", fontsize=8)
        deltas = [lookup[depth, group]["delta_vs_same_depth_A_pp"] for group in ["G", "H"]]
        paired_std = [float(np.std(lookup[depth, group]["paired_deltas_pp"], ddof=1)) for group in ["G", "H"]]
        axes[1].bar(np.arange(2) + offset, deltas, 0.34, yerr=paired_std, capsize=3,
                    color=color, label=f"{depth} layers")
    axes[0].set(xticks=np.arange(3), xticklabels=[labels[g] for g in GROUPS],
                ylabel="Best-epoch validation Macro-F1", ylim=(0, 1.10))
    axes[1].axhline(0, color="#667788", linewidth=1)
    axes[1].set(xticks=np.arange(2), xticklabels=["Remove residual", "Remove LayerNorm"],
                ylabel="Change versus same-depth full model (percentage points)")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.suptitle("Depth x component: three training seeds on one validation split")
    fig.tight_layout()
    fig.savefig(OUTPUT / "depth_component_comparison.png", dpi=180)
    plt.close(fig)
    for key, ylabel, filename in [
        ("train_loss", "Training objective (label smoothing=0.1)", "training_objective.png"),
        ("val_macro_f1", "Validation Macro-F1", "validation_macro_f1.png"),
        ("val_loss", "Validation ordinary cross-entropy", "validation_loss.png"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True)
        for ax, depth in zip(axes, [2, 4]):
            for group in GROUPS:
                values = np.array([[r[key] for r in histories[depth, seed, group]] for seed in TRAINING_SEEDS])
                mean, std = values.mean(axis=0), values.std(axis=0, ddof=1)
                ax.plot(epochs, mean, color=colors[group], label=labels[group])
                ax.fill_between(epochs, mean - std, mean + std, color=colors[group], alpha=0.1)
            ax.set(title=f"{depth} encoder layers", xlabel="Epoch", xticks=[1, 5, 10, 15, 20])
            ax.legend(fontsize=8)
        axes[0].set_ylabel(ylabel)
        fig.tight_layout()
        fig.savefig(OUTPUT / filename, dpi=180)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for group in GROUPS:
        norm = np.array([[r["preclip_gradient_norm_mean"] for r in histories[4, seed, group]]
                         for seed in TRAINING_SEEDS])
        clipped = np.array([[r["gradient_clipped_fraction"] for r in histories[4, seed, group]]
                            for seed in TRAINING_SEEDS])
        axes[0].plot(epochs, norm.mean(axis=0), color=colors[group], label=labels[group])
        axes[1].plot(epochs, clipped.mean(axis=0), color=colors[group], label=labels[group])
    axes[0].set(yscale="log", ylabel="Mean pre-clipping total gradient L2 norm")
    axes[1].set(ylabel="Fraction of updates clipped", ylim=(0, 1.05))
    for ax in axes:
        ax.set(xlabel="Epoch", xticks=[1, 5, 10, 15, 20])
        ax.legend(fontsize=8)
    fig.suptitle("Actual gradient histories: 4-layer models only, 3-seed means")
    fig.tight_layout()
    fig.savefig(OUTPUT / "four_layer_gradient_history.png", dpi=180)
    plt.close(fig)
    ratio = lookup[4, "H"]["epoch1_gradient_l2_mean"] / lookup[4, "A"]["epoch1_gradient_l2_mean"]
    lines = ["# 网络深度与残差及 LayerNorm 的交叉实验", "",
             "对比两层和四层编码器下的完整 A、无残差 G、无 LayerNorm H。"
             "复用原两层的九次训练，新增四层的九次训练；每组种子 42、43、44，各训练 20 轮。"
             "全部为原完整模型配方，未同时采用后来 M 组的位置缩放或注意力池化。", "",
             "## 公共设置", "",
             "数据划分及训练词表保持原样。标签平滑 0.1、batch size 128、学习率 0.001、"
             "AdamW 权重衰减 0.01、Dropout=0.2、d_model=128、d_ff=256、四头注意力、正弦位置编码及均值池化。"
             "每次按整体验证 Macro-F1 最高选轮次，平分时选普通验证交叉熵更低的轮次。",
             "同一深度和训练种子的三组公共参数初始化一致、每轮样本顺序一致。"
             "不同深度的参数量不同，无法逐项匹配全部初始参数；因此主要比较同一深度下移除组件的差值，"
             "再分析差值随深度的变化。所有比较均使用验证集，旧独立测试结果不变。", "",
             "## 最佳验证指标", "",
             "数值为三个训练种子各自最佳轮次的指标均值 ± 样本标准差。", "",
             "| 层数 | 配置 | 参数量 | Accuracy | Macro-F1 | 相对同深度完整模型 百分点 | 最佳轮次 |",
             "|---:|---|---:|---:|---:|---:|---|"]
    for row in aggregates:
        lines.append(f"| {row['depth']} | {row['group']} {row['name']} | {row['parameters']:,} | "
                     f"{row['accuracy_mean'] * 100:.2f}% ± {row['accuracy_sample_std'] * 100:.2f}% | "
                     f"{row['macro_f1_mean'] * 100:.2f}% ± {row['macro_f1_sample_std'] * 100:.2f}% | "
                     f"{row['delta_vs_same_depth_A_pp']:+.2f} | " + "/".join(map(str, row["best_epochs"])) + " |")
    lines += ["", "| 层数 | 移除组件 | 种子 42 差值 | 种子 43 差值 | 种子 44 差值 |",
              "|---:|---|---:|---:|---:|"]
    for depth in [2, 4]:
        for group in ["G", "H"]:
            row = lookup[depth, group]
            lines.append(f"| {depth} | {row['name']} | " + " | ".join(
                f"{v:+.2f}" for v in row["paired_deltas_pp"]) + " |")
    lines += ["", "上述差值均为 Macro-F1 的百分点变化；负值表示移除后下降。", "",
              "## 训练过程与梯度", "",
              "| 层数 | 配置 | 第 1 轮平均训练目标 | 第 20 轮平均训练目标 |",
              "|---:|---|---:|---:|"]
    for row in aggregates:
        lines.append(f"| {row['depth']} | {row['group']} | {row['first_train_objective_mean']:.4f} | "
                     f"{row['last_train_objective_mean']:.4f} |")
    lines += ["", "训练目标为带标签平滑的交叉熵。四层 G 的末轮目标高于四层完整模型，"
              "与其在当前训练设置下较难拟合训练数据的解释一致；不能单凭这一差值确定唯一原因。", "",
              "新增四层模型记录每个更新步骤的裁剪前总梯度 L2 范数，裁剪阈值统一为 1.0。", "",
              "| 四层配置 | 第 1 轮裁剪前范数均值 | 全程裁剪比例 |", "|---|---:|---:|"]
    for group in GROUPS:
        row = lookup[4, group]
        lines.append(f"| {group} {row['name']} | {row['epoch1_gradient_l2_mean']:.3f} | "
                     f"{row['training_clipped_fraction']:.2%} |")
    lines += ["", f"四层 H 的首轮平均梯度范数约为四层 A 的 {ratio:.1f} 倍，"
              "首轮训练目标也更高。它支持 LayerNorm 影响初期优化状态的解释；"
              "全部梯度保持有限，且训练中存在裁剪，不能据此声称已经发生不可控梯度爆炸。",
              "原两层训练未保存逐步梯度，因此没有补造两层的训练梯度曲线。"
              "另在两种深度的所有十八份最佳权重上，对相同的前 512 条训练样本计算一次梯度："
              "使用 eval 模式关闭 Dropout、带平滑的训练目标、累积四个等大批次、不更新、不裁剪。"
              "该结果保存在 checkpoint_gradient_probes.csv 中，属于固定检查点诊断，"
              "不是历史训练梯度，也不能直接与 train 模式下的逐步范数混比。", "",
              "## 深度交互与判断", ""]
    for row in interactions:
        lines.append(f"- {NAMES[row['group']]}：四层相对完整模型的消融差值，减去两层的对应差值，"
                     f"三种子均值为 {row['change_of_ablation_delta_4layers_minus_2layers_pp']:+.2f} 个百分点。"
                     "逐种子交互差为 " + "、".join(f"{v:+.2f}" for v in row["paired_interactions_pp"]) + "。")
    lines += ["", "LayerNorm 的移除在两种深度、三个种子下都降低了最佳验证 Macro-F1，"
              "且四层中的降幅在三个种子中都比两层更大。这为“层归一化的收益随深度增加更明显”提供了当前设置下的较一致证据。",
              "残差移除的平均变化由两层略高于完整模型转为四层低于完整模型，但四层种子 44 仍提高，"
              "因此只能说均值与训练目标支持残差在更深设置中更重要的解释，证据弱于 LayerNorm，不能概括为所有种子一致。",
              "完整四层模型的平均最佳分数并未超过完整两层模型，所以本实验支持研究组件对深度的依赖，"
              "不支持“增加层数必然提高分类准确率”。",
              "结果对应单一划分、相同学习率与有限预算，未对四层各组单独调参，也未作统计显著性检验。"
              "不能由此断定组件对所有数据和最优训练配方的普遍因果效应。", "",
              "## 图表", "", "![深度与组件对比](depth_component_comparison.png)", "",
              "![训练目标](training_objective.png)", "", "![验证 Macro-F1](validation_macro_f1.png)", "",
              "![四层梯度历史](four_layer_gradient_history.png)", "",
              "## 文件与复核", "",
              "comparison.csv、per_seed_comparison.csv 包含聚合及逐种子指标。"
              "epoch_end_updates_when_epoch_mean_objective_le_035 表示首次整轮平均训练目标不超过 0.35 的轮末累计更新数，"
              "不是精确到某批次的首次到达时间。每轮含 75 个更新，所有配置每次最多 1,500 次更新。",
              "checkpoint_gradient_probes.csv 及 gradient_probe_train_row_ids.npy 提供固定检查点梯度与对应训练行号。"
              "seed_42、seed_43、seed_44 保存九次新增训练的权重、配置、预测及逐轮梯度统计。",
              "已复核十八份最佳权重的配置、层数和开关、数据指纹、同深度初始化、完整日志、最佳轮次、"
              "保存预测与普通交叉熵重放，固定检查点梯度均有限，旧测试指标与锁定文件哈希不变。", ""]
    (OUTPUT / "深度与组件交叉结果.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
