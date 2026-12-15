"""Fixed synthetic behavioral diagnosis and equal-update semantic augmentation."""

from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timezone, timedelta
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

from diagnostic_protocol import sha256
from improved_model import ImprovedSentimentTransformer
from model import SentimentTransformer
from mean_pooling_baseline import MeanPoolingBaseline
from prepare_data import tokenize, encode
from run_experiments import train_one, evaluate, metrics, write_json, seed_everything
from run_improvement_study import ImprovedConfig
from run_mean_pooling_study import data_fingerprint


ROOT = Path("results_semantic_augmentation")
SEEDS = [42, 43, 44]
# Labels refer to the final actual experience, not the earlier expectation/hearsay.
TRAIN_TEMPLATES = [
    ("expectation", "我原来以为{a}，吃了以后发现{b}。"),
    ("expectation2", "本来觉得{a}，实际吃起来{b}。"),
    ("hearsay", "听说{a}，我自己吃了觉得{b}。"),
]
# These complete sentence templates never enter training.
DIAGNOSTIC_TEMPLATES = [
    ("expectation_unseen", "原先以为{a}，真正吃过才发现{b}。"),
    ("hearsay_unseen", "别人说{a}，但我的实际体验是{b}。"),
]
POSITIVE = ["很好吃", "非常好吃", "味道很好", "味道不错", "很美味", "特别好吃"]
NEGATIVE = ["不好吃", "很难吃", "太难吃", "味道很差", "味道不好", "非常难吃"]


@dataclass(frozen=True)
class SemanticConfig(ImprovedConfig):
    group: str = "S"
    name: str = "M with semantic augmentation"
    position_scale: float = 0.1
    pooling: str = "attention"
    augmentation_fraction: float = 0.2


def build_data():
    ROOT.mkdir(exist_ok=True)
    train_rows = [json.loads(line) for line in Path("data/prepared/train.jsonl").read_text(
        encoding="utf-8").splitlines()]
    val_rows = [json.loads(line) for line in Path("data/prepared/val.jsonl").read_text(
        encoding="utf-8").splitlines()]
    vocab = json.loads(Path("data/prepared/vocab.json").read_text(encoding="utf-8"))
    anchors = {}
    for phrase in POSITIVE + NEGATIVE:
        matches = [r for r in train_rows if phrase in r["review"]]
        if matches:
            anchors[phrase] = matches[0]["source_row_id"]
    positive = [p for p in POSITIVE if p in anchors]
    negative = [p for p in NEGATIVE if p in anchors]
    assert len(positive) >= 4 and len(negative) >= 4
    existing_texts = {r["review"] for r in train_rows + val_rows}
    output = {}
    for part, templates in [("augmentation", TRAIN_TEMPLATES), ("diagnostic", DIAGNOSTIC_TEMPLATES)]:
        records = []
        for family, template in templates:
            for pi, pos in enumerate(positive):
                for ni, neg in enumerate(negative):
                    pair_id = f"{family}_{pi}_{ni}"
                    for label, a, b in [(1, neg, pos), (0, pos, neg)]:
                        text = template.format(a=a, b=b)
                        assert text not in existing_texts
                        tokens = tokenize(text)
                        assert len(tokens) <= 40
                        records.append({"pair_id": pair_id, "family": family, "label": label,
                                        "review": text, "anchor_source_row_ids": [anchors[pos], anchors[neg]],
                                        "tokens": tokens, "ids": encode(tokens, vocab, 40)})
        output[part] = records
    # Template families are separated; sharing sentiment phrases is intentional.
    assert not {r["review"] for r in output["augmentation"]} & {r["review"] for r in output["diagnostic"]}
    audit = []
    for part, records in output.items():
        for pair in sorted({r["pair_id"] for r in records}):
            left, right = [r for r in records if r["pair_id"] == pair]
            assert {left["label"], right["label"]} == {0, 1}
            # Pair IDs must differ and remain distinguishable after frozen vocab encoding.
            assert left["ids"] != right["ids"]
            audit.append({"partition": part, "pair_id": pair,
                          "same_token_multiset": Counter(left["tokens"]) == Counter(right["tokens"]),
                          "same_id_multiset": Counter(left["ids"]) == Counter(right["ids"])})
    write_json(ROOT / "pair_audit.json", audit)
    write_json(ROOT / "augmentation_samples.json", output["augmentation"])
    write_json(ROOT / "diagnostic_samples.json", output["diagnostic"])
    for part, records in output.items():
        pd.DataFrame([{k: v for k, v in r.items() if k not in ["tokens", "ids"]} for r in records]).to_csv(
            ROOT / f"{part}_samples.csv", index=False, encoding="utf-8-sig")
    protocol = {
        "created_at_local": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "training_seeds": SEEDS, "train_template_families": [x[0] for x in TRAIN_TEMPLATES],
        "diagnostic_template_families": [x[0] for x in DIAGNOSTIC_TEMPLATES],
        "augmentation_samples": len(output["augmentation"]), "diagnostic_samples": len(output["diagnostic"]),
        "label_rule": "Actual final personal experience determines sentiment; earlier expectation/hearsay is superseded",
        "annotation": "Rule-generated synthetic labels; templates inspected by assistant; no independent human verification",
        "sampling": "Replace the last floor(20% * batch_size) original rows by synthetic samples each update; "
                    "keep 75 updates/epoch, 128 max batch size and 20 epochs. Remaining natural examples follow original order.",
        "comparison_limitation": "Augmented runs see fewer natural rows per epoch. Diagnostic templates are held out; "
                                 "sentiment phrases and abstract construction are shared, not a test of arbitrary syntax.",
        "model_selection": "Only natural validation Macro-F1, tie lower ordinary CE; no diagnostic selection",
        "data_fingerprint": data_fingerprint(Path("data/prepared")),
        "test_policy": "No test data reads/inference; keep previous independent test result unchanged",
        "test_artifact_hashes": {str(p): sha256(p) for p in
                                 [Path("results_final_test/metrics.json"), Path("results_final_test/model_lock.json")]},
        "source_sha256": sha256(__file__),
    }
    write_json(ROOT / "protocol.json", protocol)
    return output, protocol


def train_models(data, protocol):
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load("data/prepared/train.npz") as train, np.load("data/prepared/val.npz") as val:
        tensors = (torch.from_numpy(train["x"]).to(device), torch.from_numpy(train["y"]).to(device),
                   torch.from_numpy(val["x"]).to(device), torch.from_numpy(val["y"]).to(device),
                   val["source_row_id"].copy())
    synthetic_x = torch.tensor([r["ids"] for r in data["augmentation"]], device=device)
    synthetic_y = torch.tensor([r["label"] for r in data["augmentation"]], device=device)
    for seed in SEEDS:
        config = SemanticConfig(seed=seed)
        def mix(x, y, epoch, start):
            count = int(len(y) * config.augmentation_fraction)
            # Separate CPU RNG leaves training/dropout randomness untouched.
            generator = torch.Generator().manual_seed(seed * 100000 + epoch * 1000 + start)
            index = torch.randint(len(synthetic_y), (count,), generator=generator).to(device)
            return (torch.cat([x[:-count], synthetic_x[index]]),
                    torch.cat([y[:-count], synthetic_y[index]])) if count else (x, y)
        result = train_one(config, Path("data/prepared"), ROOT / f"seed_{seed}", device,
                           tensors, protocol["data_fingerprint"],
                           model_factory=ImprovedSentimentTransformer, batch_mixer=mix)
        reference = json.loads(Path(f"results_improvement_study/seed_{seed}/M/metrics.json").read_text(encoding="utf-8"))
        assert (result["initialization_info"]["reference_common_parameter_sha256"]
                == reference["initialization_info"]["reference_common_parameter_sha256"])
    print("TRAINING COMPLETED; now evaluate fixed checkpoints on held-out template families", flush=True)
    return device


def diagnose(data, protocol, device):
    rows, details = [], []
    diag = data["diagnostic"]
    x = torch.tensor([r["ids"] for r in diag], device=device)
    y = torch.tensor([r["label"] for r in diag], device=device)
    for seed in SEEDS:
        for group in ["M", "S", "E", "I"]:
            directory = {"M": Path(f"results_improvement_study/seed_{seed}/M"),
                         "S": ROOT / f"seed_{seed}/S",
                         "E": Path(f"results_final_ls01/seed_{seed}/E"),
                         "I": Path(f"results_mean_pooling_study/seed_{seed}/I")}[group]
            result = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
            checkpoint = torch.load(directory / "best.pt", map_location=device, weights_only=True)
            factory = MeanPoolingBaseline if group == "I" else SentimentTransformer if group == "E" else ImprovedSentimentTransformer
            model = factory(checkpoint["vocab_size"], **checkpoint["config"]).to(device)
            model.load_state_dict(checkpoint["model_state"])
            score, prediction, probability = evaluate(model, x, y, 128, nn.CrossEntropyLoss())
            pairs = {}
            for index, item in enumerate(diag):
                pairs.setdefault(item["pair_id"], []).append(index)
                details.append({"group": group, "seed": seed, "prediction": int(prediction[index]),
                                "positive_probability": float(probability[index]),
                                **{k: v for k, v in item.items() if k not in ["ids", "tokens"]}})
            pair_correct = np.mean([all(prediction[index] == diag[index]["label"] for index in indices)
                                    for indices in pairs.values()])
            rows.append({"group": group, "seed": seed, "selected_epoch": result["best_epoch"],
                         "natural_validation_accuracy": result["validation"]["accuracy"],
                         "natural_validation_macro_f1": result["validation"]["macro_f1"],
                         "diagnostic_accuracy": score["accuracy"], "diagnostic_macro_f1": score["macro_f1"],
                         "pair_both_correct": float(pair_correct), "diagnostic_count": len(diag),
                         "diagnostic_pairs": len(pairs)})
            np.savez_compressed(ROOT / f"diagnostic_predictions_{group}_{seed}.npz",
                                y_true=y.cpu().numpy(), y_pred=prediction, positive_probability=probability)
            print(f"DIAGNOSTIC {group} seed={seed}: accuracy={score['accuracy']:.3f}, pair={pair_correct:.3f}",flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT / "per_seed_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(details).to_json(ROOT / "diagnostic_predictions.json", orient="records", force_ascii=False, indent=2)
    aggregates = []
    for group in ["M", "S", "E", "I"]:
        part = frame[frame["group"] == group]
        aggregates.append({"group": group,
                           **{key + suffix: float(part[key].mean() if suffix == "_mean" else part[key].std(ddof=1))
                              for key in ["natural_validation_accuracy", "natural_validation_macro_f1",
                                          "diagnostic_accuracy", "diagnostic_macro_f1", "pair_both_correct"]
                              for suffix in ["_mean", "_sample_std"]}})
    for filename, digest in protocol["test_artifact_hashes"].items():
        assert sha256(filename) == digest
    write_json(ROOT / "summary.json", {"groups": aggregates, "protocol": protocol,
                                        "new_test_evaluated": False, "old_test_unchanged": True})
    report(aggregates, protocol)
    print(pd.DataFrame(aggregates).to_string(index=False))


def report(aggregates, protocol):
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.2})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, metric, title in zip(axes, ["natural_validation_macro_f1", "pair_both_correct"],
                               ["Natural validation Macro-F1", "Synthetic diagnostic: both items correct"]):
        ax.bar([r["group"] for r in aggregates], [r[metric+"_mean"] for r in aggregates],
               yerr=[r[metric+"_sample_std"] for r in aggregates], capsize=4, color="#497DA3")
        ax.set(title=title, ylim=(0,1.05), xlabel="M original / S augmented / E no position / I simple")
    fig.tight_layout()
    fig.savefig(ROOT / "semantic_comparison.png", dpi=180)
    plt.close(fig)
    lines = ["# 语义对照与训练增强实验", "",
             "本轮检验模型能否根据先前判断与实际体验的顺序判断情感，而不是追求任意词序扰动都导致分数下降。",
             f"训练增强 {protocol['augmentation_samples']} 条，独立模板诊断 {protocol['diagnostic_samples']} 条。"
             "样本来自训练集中可找到的情感短语，组合成成对表达，标签按最后实际体验确定。"
             "完整句子模板在训练和诊断间隔离，未复制原验证样本。",
             "所有样本是规则生成，模板经助手检查，尚无独立人工复核。"
             "这是一份合成行为诊断集，不是代表真实评论分布的独立测试集。"
             "情感短语和抽象句式结构在两部分共享，因此模板隔离也不等于完全分布外泛化。", "",
             "M 为此前位置系数 0.1＋注意力池化的完整模型；S 保留相同模型和训练参数，"
             "每批约 20% 自然样本替换为增强样本。三个种子各 20 轮、每轮 75 次更新，"
             "批大小与原模型一致，总更新预算相同。S 每轮自然样本暴露量更少，这一取舍需计入解释。",
             "词表保持原训练词表，不新增诊断词汇；样本长度均不超过 40。"
             "所有模型仅依据自然验证 Macro-F1 选轮次，诊断指标不参与选模。", "",
             "## 三种子结果", "",
             "成对判对率要求同一对标签相反的两句话都预测正确。", "",
             "| 模型 | 自然验证 Accuracy | 自然验证 Macro-F1 | 合成诊断 Accuracy | 成对判对率 |",
             "|---|---:|---:|---:|---:|"]
    for r in aggregates:
        lines.append(f"| {r['group']} | " + " | ".join(
            f"{r[key+'_mean']:.2%} ± {r[key+'_sample_std']:.2%}" for key in
            ["natural_validation_accuracy", "natural_validation_macro_f1", "diagnostic_accuracy", "pair_both_correct"]) + " |")
    runs = pd.read_csv(ROOT / "per_seed_comparison.csv")
    lines += ["", "增强组逐种子结果：", "",
              "| 种子 | 最佳轮次 | 自然验证 Macro-F1 | 合成诊断 Accuracy | 成对判对率 |",
              "|---:|---:|---:|---:|---:|"]
    for row in runs[runs["group"] == "S"].to_dict(orient="records"):
        lines.append(f"| {row['seed']} | {row['selected_epoch']} | {row['natural_validation_macro_f1']:.2%} | "
                     f"{row['diagnostic_accuracy']:.2%} | {row['pair_both_correct']:.2%} |")
    m,s = aggregates[:2]
    lines += ["", "## 判断", "",
              f"增强后自然验证 Macro-F1 平均变化 {100*(s['natural_validation_macro_f1_mean']-m['natural_validation_macro_f1_mean']):+.2f} 个百分点；"
              f"合成诊断成对判对率变化 {100*(s['pair_both_correct_mean']-m['pair_both_correct_mean']):+.2f} 个百分点。",
              "两项应一起评价：诊断提高而自然验证下降时，应记录语义专项学习与原任务之间的取舍，不能宣称整体性能全面改善。",
              "当前实验没有同时达到专项提升、自然指标保持以及种子稳定这三个目标，暂不建议用 S 替换 M。"
              "仅在两类期望/传闻与实际体验句式上得到结果，尚未覆盖独立的否定范围和一般转折能力测试。",
              "无位置编码 E 和简单均值模型 I 对可见词元多重集合相同的两句话具有置换不变性，"
              "这部分成对样本构成结构性挑战；完整检查见 pair_audit.json。分词可能改变词元边界，"
              "不能未经检查就把所有句对都当作严格同词集合。",
              "本轮全部参数和模板固定后一次性执行，没有根据诊断分数继续调参或挑选轮次。"
              "三种子只反映训练随机性，不是三份独立诊断语料。诊断模板规模有限，暂无显著性检验或新版独立测试结论。", "",
              "## 文件", "", "![自然验证与成对诊断](semantic_comparison.png)", "",
              "augmentation_samples.json/csv 保存训练用样本、训练来源行号；diagnostic_samples.json/csv 保存独立模板句对；"
              "pair_audit.json 保存词元集合相等性审计；protocol.json 保存固定规则；"
              "per_seed_comparison.csv 与 diagnostic_predictions.json 为全部指标和逐句预测。",
              "seed_42、seed_43、seed_44/S 保存新增模型最佳权重和完整日志。"
              "旧独立测试文件哈希不变，没有读取测试样本或重新测试。", ""]
    (ROOT / "语义增强实验结果.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    if (ROOT / "summary.json").exists():
        print("Study already completed; use the saved report. No retraining.")
        return
    data, protocol = build_data()
    device = train_models(data, protocol)
    diagnose(data, protocol, device)


if __name__ == "__main__":
    main()
