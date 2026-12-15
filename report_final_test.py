"""Verify cached test outputs and render the report without model inference."""

from datetime import datetime
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_experiments import metrics, write_json


ROOT = Path("results_final_test")


def main():
    result = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))
    lock = json.loads((ROOT / "model_lock.json").read_text(encoding="utf-8"))
    state = json.loads((ROOT / "evaluation_state.json").read_text(encoding="utf-8"))
    assert state["status"] == "completed" and state["test_inference_passes"] == 1
    assert result["test_evaluated"] and result["test_inference_passes"] == 1
    assert lock == result["model_lock"]
    assert datetime.fromisoformat(lock["locked_at_local"]) < datetime.fromisoformat(result["evaluated_at_local"])
    assert hashlib.sha256((ROOT / "final_model.pt").read_bytes()).hexdigest() == lock["checkpoint_sha256"]
    assert hashlib.sha256((ROOT / "vocab.json").read_bytes()).hexdigest() == lock["vocabulary_sha256"]
    with np.load(ROOT / "test_predictions.npz") as saved:
        y, predicted = saved["y_true"].copy(), saved["y_pred"].copy()
        logits = saved["logits"].astype(np.float64)
        probability = saved["probabilities"].copy()
        ids = saved["source_row_id"].copy()
    np.testing.assert_array_equal(np.argmax(logits, axis=1), predicted)
    shifted = logits - logits.max(axis=1, keepdims=True)
    calculated_probability = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(calculated_probability, probability, rtol=1e-12, atol=1e-12)
    independent_ce = float(np.mean(np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(y)), y]))
    assert abs(independent_ce - result["test"]["loss"]) < 1e-12
    recalculated = metrics(y, predicted)
    for key in ["accuracy", "precision", "recall", "f1", "macro_precision", "macro_recall", "macro_f1"]:
        assert abs(recalculated[key] - result["test"][key]) < 1e-12
    confusion = np.zeros((2, 2), dtype=np.int64)
    np.add.at(confusion, (y, predicted), 1)
    np.testing.assert_array_equal(confusion, result["test"]["confusion_matrix"])
    assert len(y) == 1198 and int(np.trace(confusion)) == result["test"]["correct"]
    details = pd.read_csv(ROOT / "test_predictions.csv", encoding="utf-8-sig")
    errors = pd.read_csv(ROOT / "test_errors.csv", encoding="utf-8-sig")
    np.testing.assert_array_equal(details["source_row_id"], ids)
    np.testing.assert_array_equal(details["label"], y)
    np.testing.assert_array_equal(details["prediction"], predicted)
    assert len(errors) == int(np.sum(y != predicted)) == result["test"]["errors"]
    breakdown = details.groupby("was_truncated").agg(
        count=("correct", "size"), correct=("correct", "sum"), accuracy=("correct", "mean")
    ).reset_index()
    breakdown["errors"] = breakdown["count"] - breakdown["correct"]
    breakdown.to_csv(ROOT / "truncation_error_counts.csv", index=False, encoding="utf-8-sig")
    figure, ax = plt.subplots(figsize=(7.6, 5.5))
    image = ax.imshow(confusion, cmap="Blues", vmin=0, vmax=confusion.max())
    row_rates = confusion / confusion.sum(axis=1, keepdims=True)
    for row in range(2):
        for col in range(2):
            ax.text(col, row, f"{confusion[row, col]}\n{row_rates[row, col]:.1%} of true class",
                    ha="center", va="center", fontsize=12,
                    color="white" if confusion[row, col] > confusion.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Negative (0)", "Positive (1)"],
           yticklabels=["Negative (0)", "Positive (1)"], xlabel="Predicted label", ylabel="True label")
    ax.set_title("Held-out test: full Transformer, seed 42, epoch 2")
    figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Sample count")
    figure.tight_layout()
    figure.savefig(ROOT / "confusion_matrix.png", dpi=180, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)
    validation, test = result["validation_of_same_checkpoint"], result["test"]
    comparison = pd.DataFrame([
        {"metric": key, "validation": validation[key], "test": test[key],
         "test_minus_validation": test[key] - validation[key]}
        for key in ["accuracy", "precision", "recall", "f1", "macro_precision", "macro_recall", "macro_f1", "loss"]
    ])
    comparison.to_csv(ROOT / "validation_test_comparison.csv", index=False, encoding="utf-8-sig")
    write_report(result, breakdown)
    write_json(ROOT / "verification.json", {
        "saved_predictions_verified": True, "ordinary_ce_recomputed_from_logits": independent_ce,
        "confusion_matrix_verified": True, "model_and_vocab_hashes_verified": True,
        "model_locked_before_test": True, "additional_test_inference_passes": 0,
    })
    print(comparison.to_string(index=False), flush=True)
    print("PASS: saved predictions, independent ordinary CE, confusion counts, locked model and vocab hashes")
    print("Report generated from cached predictions; no additional test inference")


def write_report(result, breakdown):
    test, validation, lock = result["test"], result["validation_of_same_checkpoint"], result["model_lock"]
    lines = [
        "# 最终独立测试集评估", "",
        f"锁定的完整 Transformer 在 {test['count']} 条保留测试评论上判对 {test['correct']} 条，"
        f"准确率 {test['accuracy']:.2%}，Macro-F1 {test['macro_f1']:.2%}。"
        "这是单一已锁定权重的一次测试结果，未在测试集上比较模型、挑选种子或调节阈值。", "",
        "## 评估对象与流程", "",
        "评估对象为完整 A 组、训练种子 42、标签平滑 0.1、验证 Macro-F1 最高的第 2 轮权重。"
        "模型保留位置编码、四头注意力、两层编码器、残差和 LayerNorm。"
        "128 维嵌入、前馈层 256 维、序列长度 40；分类使用忽略 PAD 的均值池化。",
        f"模型锁定时间为 {lock['locked_at_local']}，测试完成时间为 {result['evaluated_at_local']}。"
        "模型配置、词表与权重哈希在打开测试文件前保存。测试预测采用两个 logits 的 argmax，"
        "测试损失采用不带标签平滑的普通交叉熵。",
        "使用原训练词表和 jieba 分词规则，不在测试集重建词表。测试集含负类 798 条、正类 400 条，"
        "与训练集及验证集没有相同评论或行号交叉。"
        f"其中 {result['test_preprocessing']['truncated_count']} 条输入超过 40 词元而被截断，"
        f"可见词元的 UNK 比例约 {result['test_preprocessing']['unknown_fraction_of_visible_tokens']:.2%}。", "",
        "## 与同一权重验证结果对比", "",
        "Precision、Recall、F1 以 label=1 为正类，Macro-F1 为两类 F1 的算术平均。"
        "下表验证值来自相同的单一权重，不使用三训练种子的均值作直接对比。", "",
        "| 指标 | 同一权重验证集 | 独立测试集 | 测试相对验证百分点 |",
        "|---|---:|---:|---:|",
    ]
    for key, name in [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
                      ("f1", "F1"), ("macro_precision", "Macro-Precision"),
                      ("macro_recall", "Macro-Recall"), ("macro_f1", "Macro-F1")]:
        lines.append(f"| {name} | {validation[key]:.2%} | {test[key]:.2%} | "
                     f"{100 * (test[key] - validation[key]):+.2f} |")
    lines += ["", f"普通交叉熵：验证 {validation['loss']:.4f}，测试 {test['loss']:.4f}。",
              f"本次测试 Accuracy 比验证低 {abs(result['test_minus_validation_accuracy_pp']):.2f} 个百分点，"
              f"Macro-F1 低 {abs(result['test_minus_validation_macro_f1_pp']):.2f} 个百分点。"
              "此前简单模型的 90.42% 是另一模型的三种子验证均值，不能作为本次单一完整模型的测试指标。", "",
              "## 各类别结果与混淆矩阵", "",
              "| 类别 | 样本数 | Precision | Recall | F1 |", "|---|---:|---:|---:|---:|"]
    for key, label in [("negative", "负类 0"), ("positive", "正类 1")]:
        row = test["classification_report"][key]
        lines.append(f"| {label} | {int(row['support'])} | {row['precision']:.2%} | "
                     f"{row['recall']:.2%} | {row['f1-score']:.2%} |")
    lines += ["", "混淆矩阵行表示原标签，列表示预测标签。", "",
              "| 原标签 | 预测负类 | 预测正类 |", "|---|---:|---:|",
              f"| 负类 0 | {test['confusion_matrix'][0][0]} | {test['confusion_matrix'][0][1]} |",
              f"| 正类 1 | {test['confusion_matrix'][1][0]} | {test['confusion_matrix'][1][1]} |", "",
              "![独立测试混淆矩阵](confusion_matrix.png)", "",
              "负类召回率高于正类，正面评论漏判仍是当前模型的薄弱处。"
              "测试共 135 条错误，其中 56 条原负类被预测为正类，79 条原正类被预测为负类。", "",
              "## 错误样例观察", "",
              "以下按每个错误方向的预测置信度由高到低各取三条，是便于检查的样例，不能据此估算总体标签噪声比例。"
              "source_row_id 为原 CSV 去掉表头后的零基行号。", "",
              "| source_row_id | 原标签 | 预测 | 预测类别概率 | 评论原文 |", "|---:|---:|---:|---:|---|"]
    for filename in ["examples_negative_as_positive.json", "examples_positive_as_negative.json"]:
        for row in json.loads((ROOT / filename).read_text(encoding="utf-8")):
            review = row["review"].replace("|", "\\|").replace("\n", " ").replace("\r", " ")
            lines.append(f"| {row['source_row_id']} | {row['label']} | {row['prediction']} | "
                         f"{row['predicted_class_probability']:.2%} | {review} |")
    lines += ["", "部分高置信错例的原标签与字面情绪存在不一致，例如“挺好吃，送餐快。”原标签为负类，"
              "而“菜太难吃了！一次够了！再也不买了”原标签为正类，提示可能存在标注噪声或缺失语境。"
              "这是错误分析中的观察，尚未经过独立人工复核，不能断定所有这些记录都标错，"
              "也不能据此推算修正后的真实准确率。",
              "全部指标仍严格按原始测试标签计算，未删除、修改上述错例或据此重新训练。", "",
              "输入是否截断的描述性统计如下，未据此调整模型：", "",
              "| 输入被截断 | 数量 | 判对 | 错误 | Accuracy |", "|---|---:|---:|---:|---:|"]
    for row in breakdown.to_dict(orient="records"):
        lines.append(f"| {'是' if row['was_truncated'] else '否'} | {row['count']} | {row['correct']} | "
                     f"{row['errors']} | {row['accuracy']:.2%} |")
    lines += ["", "## 结果范围与文件", "",
              "本结果衡量的是同一外卖评论数据源中保留样本的泛化表现，不能自动推广为其他平台或真实部署数据的准确率。"
              "测试结果产生后没有更改配置、权重或阈值，也没有继续用该测试集选择其他模型。", "",
              "- model_lock.json：打开测试集前锁定的配置、权重与词表哈希。",
              "- metrics.json：测试指标、相同权重的验证指标及数据交叉检查。",
              "- test_predictions.npz、test_predictions.csv：保存的 logits、概率、标签、行号和预测明细。",
              "- test_errors.csv：135 条按原标签计算的错误记录。",
              "- final_model.pt、vocab.json：锁定的最终权重与训练词表。",
              "- verification.json：从缓存预测独立复核分类指标和普通交叉熵的结果。", "",
              "评估程序检测到已有 metrics.json 后只返回缓存结果，不新增模型测试推理；"
              "报告生成程序只读取保存的预测，不调用模型。", ""]
    (ROOT / "最终泛化评估结果.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
