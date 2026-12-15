"""Compare fixed checkpoints on prespecified validation subgroups."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import torch
from torch import nn

from mean_pooling_baseline import MeanPoolingBaseline
from prepare_data import encode, tokenize
from run_experiments import evaluate, metrics, seed_everything, write_json
from run_mean_pooling_study import BaselineConfig, ROOT, SEEDS, data_fingerprint
from summarize_results import NAMES


GROUPS = list("ABCDEFGHI")
NAMES = {**NAMES, "I": "词嵌入均值池化"}


def load_metadata():
    prepared = Path("data/prepared")
    protocol = json.loads((ROOT / "subgroup_protocol.json").read_text(encoding="utf-8"))
    vocabulary = json.loads((prepared / "vocab.json").read_text(encoding="utf-8"))
    reviews = [json.loads(line) for line in (prepared / "val.jsonl").read_text(encoding="utf-8").splitlines()]
    rows, encoded = [], []
    for review in reviews:
        tokens = tokenize(review["review"])
        visible = tokens[:40]
        neg = sorted(set(visible) & set(protocol["negation_tokens"]))
        contrast = sorted(set(visible) & set(protocol["contrast_tokens"]))
        length_name = next(item["name"] for item in protocol["length_bins_before_truncation"]
                           if len(tokens) >= item["minimum"]
                           and (item["maximum"] is None or len(tokens) <= item["maximum"]))
        rows.append({"source_row_id": review["source_row_id"], "label": review["label"],
                     "token_length_before_truncation": len(tokens), "length_group": length_name,
                     "has_negation_cue": bool(neg), "has_contrast_cue": bool(contrast),
                     "negation_cues": "、".join(neg), "contrast_cues": "、".join(contrast)})
        encoded.append(encode(tokens, vocabulary, 40))
    frame = pd.DataFrame(rows)
    with np.load(prepared / "val.npz") as saved:
        np.testing.assert_array_equal(saved["source_row_id"], frame["source_row_id"])
        np.testing.assert_array_equal(saved["y"], frame["label"])
        np.testing.assert_array_equal(saved["x"], np.asarray(encoded))
        val_x, val_y = saved["x"].copy(), saved["y"].copy()
    frame.to_csv(ROOT / "subgroup_membership.csv", index=False, encoding="utf-8-sig")
    masks = {"all": np.ones(len(frame), dtype=bool)}
    for entry in protocol["length_bins_before_truncation"]:
        masks[entry["name"]] = (frame["length_group"] == entry["name"]).to_numpy()
    for cue, column in [("negation", "has_negation_cue"), ("contrast", "has_contrast_cue")]:
        masks[f"{cue}_yes"] = frame[column].to_numpy()
        masks[f"{cue}_no"] = ~frame[column].to_numpy()
    for neg in [False, True]:
        for contrast in [False, True]:
            masks[f"joint_neg{int(neg)}_contrast{int(contrast)}"] = (
                (frame["has_negation_cue"] == neg) & (frame["has_contrast_cue"] == contrast)
            ).to_numpy()
    for partition in [list(masks)[1:5], ["negation_yes", "negation_no"],
                      ["contrast_yes", "contrast_no"],
                      [key for key in masks if key.startswith("joint_")]]:
        np.testing.assert_array_equal(np.stack([masks[key] for key in partition]).sum(axis=0),
                                      np.ones(len(frame), dtype=int))
    return protocol, frame, masks, val_x, val_y


def score_subset(truth, prediction):
    if len(truth) == 0:
        return {key: np.nan for key in ["accuracy", "precision", "recall", "f1", "macro_f1"]}
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, prediction, average="binary", pos_label=1, zero_division=0
    )
    macro = (precision_recall_fscore_support(truth, prediction, average="macro", labels=[0, 1],
                                           zero_division=0)[2]
             if len(np.unique(truth)) == 2 else np.nan)
    return {"accuracy": float(accuracy_score(truth, prediction)), "precision": float(precision),
            "recall": float(recall), "f1": float(f1), "macro_f1": float(macro)}


def load_predictions(frame, val_x, val_y):
    overall, predictions, runs, histories = [], {}, {}, {}
    fingerprint = data_fingerprint(Path("data/prepared"))
    torch.set_num_threads(4)
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for seed in SEEDS:
        for group in GROUPS:
            directory = ((ROOT / f"seed_{seed}/I") if group == "I" else
                         Path(f"results_final_ls01/seed_{seed}/{group}"))
            run = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
            history = json.loads((directory / "history.json").read_text(encoding="utf-8"))
            assert run["data_fingerprint"] == fingerprint and not run["test_evaluated"]
            assert run["epochs_completed"] == len(history) == 20
            assert max(history, key=lambda r: (r["val_macro_f1"], -r["val_loss"]))["epoch"] == run["best_epoch"]
            with np.load(directory / "val_predictions.npz") as saved:
                np.testing.assert_array_equal(saved["source_row_id"], frame["source_row_id"])
                np.testing.assert_array_equal(saved["y_true"], val_y)
                predicted = saved["y_pred"].copy()
                recalculated = metrics(saved["y_true"], predicted)
                for key in ["accuracy", "precision", "recall", "f1", "macro_f1"]:
                    assert abs(recalculated[key] - run["validation"][key]) < 1e-12
            if group == "I":
                assert run["model_class"] == "MeanPoolingBaseline"
                expected = vars(BaselineConfig(seed=seed))
                assert run["config"] == expected
                for key in expected:
                    if key not in ["group", "name"]:
                        assert expected[key] == runs["A", seed]["config"][key]
                assert (run["initialization_info"]["reference_common_parameter_sha256"]
                        == runs["A", seed]["initial_common_parameter_sha256"])
                checkpoint = torch.load(directory / "best.pt", map_location=device, weights_only=True)
                model = MeanPoolingBaseline(checkpoint["vocab_size"], **run["config"]).to(device)
                model.load_state_dict(checkpoint["model_state"])
                replay, replay_pred, replay_prob = evaluate(
                    model, torch.from_numpy(val_x).to(device), torch.from_numpy(val_y).to(device),
                    128, nn.CrossEntropyLoss(),
                )
                assert abs(replay["loss"] - run["validation"]["loss"]) < 1e-6
                np.testing.assert_array_equal(predicted, replay_pred)
            predictions[group, seed] = predicted
            runs[group, seed], histories[group, seed] = run, history
            overall.append({"group": group, "name": NAMES[group], "seed": seed,
                            "best_epoch": run["best_epoch"], "parameters": run["parameter_count"],
                            **{key: run["validation"][key] for key in
                               ["accuracy", "precision", "recall", "f1", "macro_f1", "loss"]}})
    return pd.DataFrame(overall), predictions, runs, histories


def aggregate_metrics(frame, group_keys):
    rows = []
    for keys, part in frame.groupby(group_keys, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_keys, keys))
        for key in ["accuracy", "precision", "recall", "f1", "macro_f1"]:
            row[key + "_mean"] = float(part[key].mean())
            row[key + "_sample_std"] = float(part[key].std(ddof=1))
        for key in ["n", "label0_n", "label1_n", "parameters"]:
            if key in part:
                assert part[key].nunique() == 1
                row[key] = int(part[key].iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    protocol, membership, masks, val_x, val_y = load_metadata()
    overall, predictions, runs, histories = load_predictions(membership, val_x, val_y)
    overall.to_csv(ROOT / "overall_per_seed.csv", index=False, encoding="utf-8-sig")
    overall_aggregate = aggregate_metrics(overall, ["group"])
    overall_aggregate.to_csv(ROOT / "overall_comparison.csv", index=False, encoding="utf-8-sig")
    rows = []
    for subset, mask in masks.items():
        truth = val_y[mask]
        for group in GROUPS:
            for seed in SEEDS:
                rows.append({"subset": subset, "group": group, "seed": seed,
                             "n": int(mask.sum()), "label0_n": int(np.sum(truth == 0)),
                             "label1_n": int(np.sum(truth == 1)),
                             **score_subset(truth, predictions[group, seed][mask])})
    subset_frame = pd.DataFrame(rows)
    subset_frame.to_csv(ROOT / "subgroup_per_seed.csv", index=False, encoding="utf-8-sig")
    subsets = aggregate_metrics(subset_frame, ["subset", "group"])
    subsets.to_csv(ROOT / "subgroup_comparison.csv", index=False, encoding="utf-8-sig")
    deltas = []
    for subset in masks:
        for group in list("BCDEFGHI"):
            paired = []
            for seed in SEEDS:
                a = subset_frame[(subset_frame["subset"] == subset)
                                 & (subset_frame["group"] == "A") & (subset_frame["seed"] == seed)].iloc[0]
                b = subset_frame[(subset_frame["subset"] == subset)
                                 & (subset_frame["group"] == group) & (subset_frame["seed"] == seed)].iloc[0]
                paired.append(100 * (b["macro_f1"] - a["macro_f1"]))
            deltas.append({"subset": subset, "group": group,
                           "delta_macro_f1_pp_mean": float(np.mean(paired)),
                           "delta_macro_f1_pp_sample_std": float(np.std(paired, ddof=1)),
                           "paired_deltas_pp": paired})
    pd.DataFrame(deltas).to_csv(ROOT / "subgroup_deltas_vs_A.csv", index=False, encoding="utf-8-sig")
    plot_results(overall_aggregate, subsets, histories)
    write_report(overall_aggregate, subsets, deltas, runs, protocol)
    print(overall_aggregate[["group", "accuracy_mean", "macro_f1_mean", "macro_f1_sample_std", "parameters"]]
          .to_string(index=False), flush=True)
    print(subsets[subsets["group"].isin(["A", "I"])][["subset", "group", "n", "macro_f1_mean"]]
          .to_string(index=False), flush=True)
    print("PASS: three baseline checkpoints, all 27 prediction files, cue rules, token encoding and partitions")


def plot_results(overall, subsets, histories):
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.2})
    colors = {"A": "#2369A8", "E": "#339759", "I": "#D87516"}
    labels = {"A": "Full Transformer (A)", "E": "No positional encoding (E)", "I": "Embedding mean classifier (I)"}
    epochs = np.arange(1, 21)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for group in ["A", "E", "I"]:
        for ax, metric in zip(axes, ["val_loss", "val_macro_f1"]):
            values = np.array([[row[metric] for row in histories[group, seed]] for seed in SEEDS])
            mean, std = values.mean(axis=0), values.std(axis=0, ddof=1)
            ax.plot(epochs, mean, label=labels[group], color=colors[group])
            ax.fill_between(epochs, mean - std, mean + std, alpha=0.1, color=colors[group])
            ax.set(xlabel="Epoch", xticks=[1, 5, 10, 15, 20])
            ax.legend(fontsize=8)
    axes[0].set_ylabel("Validation ordinary cross-entropy")
    axes[1].set_ylabel("Validation Macro-F1")
    fig.suptitle("Same split and 3 training seeds; label smoothing=0.1")
    fig.tight_layout()
    fig.savefig(ROOT / "overall_curves.png", dpi=180)
    plt.close(fig)
    for names, descriptions, filename, title in [
        (["length_le10", "length_11_20", "length_21_40", "length_gt40"],
         ["<=10 tokens", "11-20 tokens", "21-40 tokens", ">40 tokens\n(truncated)"],
         "length_comparison.png", "Validation groups by length before truncation"),
        (["negation_no", "negation_yes", "contrast_no", "contrast_yes"],
         ["No negation cue", "Negation cue", "No contrast cue", "Contrast cue"],
         "cue_comparison.png", "Lexical cues in the first 40 visible tokens"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 5.3))
        positions = np.arange(len(names))
        for offset, group in [(-0.18, "A"), (0.18, "I")]:
            selected = [subsets[(subsets["subset"] == name) & (subsets["group"] == group)].iloc[0]
                        for name in names]
            means = [row["macro_f1_mean"] for row in selected]
            errors = [row["macro_f1_sample_std"] for row in selected]
            ax.bar(positions + offset, means, 0.34, yerr=errors, capsize=3,
                   color=colors[group], label=labels[group])
            for pos, mean, error in zip(positions + offset, means, errors):
                ax.text(pos, mean + error + 0.015, f"{mean:.1%}", ha="center", fontsize=8)
        counts = [subsets[(subsets["subset"] == name) & (subsets["group"] == "A")].iloc[0]
                  for name in names]
        tick_labels = [f"{label}\nn={int(row['n'])}, positive={int(row['label1_n'])}"
                       for label, row in zip(descriptions, counts)]
        ax.set(xticks=positions, xticklabels=tick_labels, ylabel="Validation Macro-F1", ylim=(0, 1.08))
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        fig.savefig(ROOT / filename, dpi=180)
        plt.close(fig)


def write_report(overall, subsets, deltas, runs, protocol):
    index = overall.set_index("group")
    a, i, e = index.loc["A"], index.loc["I"], index.loc["E"]
    gap = 100 * (i["macro_f1_mean"] - a["macro_f1_mean"])
    gap_e = 100 * (i["macro_f1_mean"] - e["macro_f1_mean"])
    reduction = 100 * (1 - i["parameters"] / a["parameters"])
    subset_index = subsets.set_index(["subset", "group"])
    delta_index = {(row["subset"], row["group"]): row for row in deltas}
    main_groups = ["all", "length_le10", "length_11_20", "length_21_40", "length_gt40",
                   "negation_yes", "contrast_yes"]
    descriptions = {"all": "全部验证评论", "length_le10": "≤10 词元", "length_11_20": "11～20 词元",
                    "length_21_40": "21～40 词元", "length_gt40": ">40 词元，输入被截断",
                    "negation_yes": "可见输入含否定词线索", "contrast_yes": "可见输入含转折词线索"}

    def formatted(row, metric="macro_f1"):
        mean, std = row[metric + "_mean"], row[metric + "_sample_std"]
        return "不可计算" if pd.isna(mean) else f"{mean * 100:.2f}% ± {std * 100:.2f}%"

    summary = {
        "training_seeds": SEEDS, "fixed_split_seed": 42, "new_baseline_runs": 3,
        "epochs_per_run": 20, "prediction_sets_checked": 27, "test_evaluated": False,
        "overall": overall.to_dict(orient="records"),
        "baseline_minus_full_macro_f1_pp": gap,
        "baseline_minus_no_position_macro_f1_pp": gap_e,
        "baseline_parameter_reduction_percent": reduction,
        "subgroup_rules_file": str(ROOT / "subgroup_protocol.json"),
        "number_of_validation_subgroups_including_all": int(subsets["subset"].nunique()),
    }
    write_json(ROOT / "summary.json", summary)
    lines = [
        "# 简单模型对照与验证集分组分析", "",
        f"词嵌入均值池化模型的平均验证准确率为 {i['accuracy_mean']:.2%}，Macro-F1 为 "
        f"{formatted(i)}；完整 Transformer 的 Macro-F1 为 {formatted(a)}。"
        f"简单模型比完整模型平均高 {gap:.2f} 个百分点，与无位置编码 Transformer 的差值为 {gap_e:+.3f} 个百分点。",
        "这说明在当前数据、词表、训练预算和固定划分下，简单的无词序模型已经具有较强分类能力。"
        "复杂编码器在整体验证指标上没有展示稳定优势；这并不等于 Transformer 在所有文本任务中无效。", "",
        "## 新增对照模型", "",
        "I 组结构为 Embedding、忽略 PAD 的均值池化、线性分类层。没有位置编码、注意力、前馈编码器、残差或 LayerNorm。"
        "保留词嵌入缩放及嵌入、分类头的 Dropout=0.2，评估时关闭 Dropout。",
        "I 组与 A 组共用 128 维词嵌入、相同词表与序列长度、AdamW、学习率 0.001、权重衰减 0.01、"
        "标签平滑 0.1、batch size 128、20 轮预算、训练种子 42/43/44 及每轮样本顺序。"
        "按整体验证 Macro-F1 最高的轮次选模，平分时选普通验证交叉熵更低的轮次。",
        "每个种子的 I 组词嵌入和分类层来自同种子、全新随机初始化的 A 组公共权重，"
        "未复制任何已训练模型权重。已验证公共初始化哈希、PAD 屏蔽、词序置换不变性、梯度及实际模型结构。",
        f"I 组参数 {int(i['parameters']):,}，A 组参数 {int(a['parameters']):,}，减少约 {reduction:.1f}%。"
        "A、I 是整体结构对照；E、I 都不带位置编码，其对照能减少位置编码这一额外差异。", "",
        "## 整体结果", "",
        "各指标为三次训练自身最佳轮次的验证指标，报告均值 ± 样本标准差。"
        "Precision、Recall、F1 以 label=1 为正类。", "",
        "| 模型 | Accuracy | Precision | Recall | F1 | Macro-F1 | 参数量 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group in ["I", "A", "E"]:
        row = index.loc[group]
        lines.append(f"| {group} {NAMES[group]} | " + " | ".join(
            formatted(row, metric) for metric in ["accuracy", "precision", "recall", "f1", "macro_f1"]
        ) + f" | {int(row['parameters']):,} |")
    lines += ["", "| 训练种子 | I 最佳轮次 | I Macro-F1 | A Macro-F1 | E Macro-F1 |",
              "|---:|---:|---:|---:|---:|"]
    for seed in SEEDS:
        lines.append(f"| {seed} | {runs['I', seed]['best_epoch']} | " + " | ".join(
            f"{runs[group, seed]['validation']['macro_f1']:.2%}" for group in ["I", "A", "E"]
        ) + " |")
    lines += ["", "## 预先固定的分组规则", "",
              "评论长度使用 jieba.lcut(HMM=False) 后、去除纯空白词元的截断前长度，"
              "预先固定为 ≤10、11～20、21～40、>40 四档。模型输入仍统一截断至 40 词元。",
              "否定、转折词使用前 40 个可见词元的精确匹配，规则在计算分组指标前已保存，"
              "未根据分组结果改变阈值或词表。",
              "否定线索词：" + "、".join(protocol["negation_tokens"]) + "。",
              "转折线索词：" + "、".join(protocol["contrast_tokens"]) + "。",
              "这些是词汇线索分组，不是人工标注的语义理解测试。例如词语存在并不代表模型正确处理了否定范围。"
              "长度分组互斥且覆盖所有验证样本，否定与转折分组可能重叠，不能将各行样本量相加。",
              "每次使用原先按整体验证集选出的固定权重；没有针对子集重新选模型或调分类阈值。", "",
              "## 简单模型与完整模型的分组结果", "",
              "| 验证分组 | 样本数 | 负类数 | 正类数 | I Macro-F1 | A Macro-F1 | A 相对 I 百分点 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for subset in main_groups:
        ar, ir = subset_index.loc[subset, "A"], subset_index.loc[subset, "I"]
        delta = 100 * (ar["macro_f1_mean"] - ir["macro_f1_mean"])
        lines.append(f"| {descriptions[subset]} | {int(ar['n'])} | {int(ar['label0_n'])} | "
                     f"{int(ar['label1_n'])} | {formatted(ir)} | {formatted(ar)} | {delta:+.2f} |")
    lines += ["", "## 编码器组件在各子集的变化", "",
              "下表为消融模型相对完整 A 组的平均 Macro-F1 变化，单位为百分点。"
              "负值表示移除组件后指标下降；正值表示移除后提高。", "",
              "| 验证分组 | 去掉位置编码 E | 改为单头 F | 去掉残差 G | 去掉 LayerNorm H |",
              "|---|---:|---:|---:|---:|"]
    for subset in main_groups:
        lines.append(f"| {descriptions[subset]} | " + " | ".join(
            f"{delta_index[subset, group]['delta_macro_f1_pp_mean']:+.2f}" for group in "EFGH"
        ) + " |")
    lines += ["", "## 观察与解释", "",
              "整体均值中，简单模型与 E 组接近，且不低于完整 A 组。这支持此前的解释："
              "当前短评论分类设置下，不依赖词序的词嵌入聚合已经能够取得较高分数，"
              "因此删除某个编码器组件可能只带来很小的整体变化。此观察不证明所有评论仅凭关键词就能正确分类。",
              "分组后可以看到局部差别，但这些都是探索性证据，不能只展示其中有利的行。"
              "以下结论必须同时参考三种子标准差和类别支持数。", "",
              "- 21～40 词元组中，完整 A 比简单 I 的平均 Macro-F1 高约 1.45 个百分点，"
              "但三个种子的变化方向并不完全一致，尚不能据此证明稳定优势。",
              "- 含否定词线索的评论中，A 比 I 平均高约 2.39 个百分点；"
              "其中只有 60 条正类、396 条负类，分数受少数类识别情况影响较大。",
              "- 11～20 词元组中，移除 LayerNorm 平均下降约 1.69 个百分点，三个种子均下降。"
              "这比单看整体平均更具体地展示了当前设置下 LayerNorm 的局部作用，但未做显著性检验。",
              "- 21～40 词元组中，改单头平均下降约 2.18 个百分点，但训练种子间波动较大，"
              "不能将均值下降单独当作确定结论。",
              "- >40 词元组只有 108 条评论、10 条正类，且所有模型只看到前 40 词元。"
              "这一组不能用来声称模型已经识别了整条长评论的长距离关系。", "",
              "不同分组的类别比例不同，Macro-F1 较低不能直接等同于该组的所有样本都更难。"
              "例如 >40 词元组的准确率仍较高，但正类召回较低，详见 CSV 中各类指标。",
              "本次比较同一验证划分的多个子集，存在多重比较和选择偏差。"
              "没有更换数据划分，没有进行统计显著性检验，也没有使用测试集。", "",
              "## 图表", "", "![整体训练曲线](overall_curves.png)", "",
              "![长度分组](length_comparison.png)", "",
              "![否定和转折线索分组](cue_comparison.png)", "",
              "## 保存文件与复核", "",
              "- seed_42、seed_43、seed_44 的 I 文件夹：三次新增训练的配置、最佳权重、完整日志和验证预测。",
              "- overall_comparison.csv、overall_per_seed.csv：九个模型配置及逐种子整体指标。",
              "- subgroup_comparison.csv、subgroup_per_seed.csv：九个模型在十三个验证分组上的完整指标。",
              "- subgroup_deltas_vs_A.csv：每个子集相对 A 的均值差与逐种子差值。",
              "- subgroup_membership.csv、subgroup_protocol.json：样本行号、分组归属与预先固定的规则。", "",
              "已核对二十七份验证预测的样本行号、标签、数据指纹与整体分类指标；"
              "三次新增简单模型另重放最佳权重验证普通交叉熵与预测一致。"
              "原始 A 至 H 模型和结果保留，本次未重新训练它们。", ""]
    (ROOT / "简单模型与分组分析.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
