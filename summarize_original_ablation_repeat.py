"""Replay original-model seed replication, archive evidence, and retain all seeds."""

from dataclasses import asdict, replace
import hashlib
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

from model import SentimentTransformer
from run_experiments import configurations, evaluate, metrics, seed_everything, common_initialization_hash, write_json
from run_original_ablation_repeat import ROOT, OUTPUT, OLD_SEEDS, NEW_SEEDS, digest
from summarize_results import NAMES


GROUPS = list("ABCDEFGH")
SCORE_KEYS = ["accuracy", "precision", "recall", "f1", "macro_f1", "loss"]


def aggregate(frame, records, phase, seeds):
    rows = []
    for group in GROUPS:
        part = frame[(frame.group == group) & frame.seed.isin(seeds)]
        deltas = [100 * (records[group, seed]["validation"]["macro_f1"] -
                         records["A", seed]["validation"]["macro_f1"]) for seed in seeds]
        rows.append(dict(
            phase=phase, group=group, name=NAMES[group], seeds=seeds,
            **{key + suffix: float(part[key].mean() if suffix == "_mean" else part[key].std(ddof=1))
               for key in SCORE_KEYS for suffix in ["_mean", "_sample_std"]},
            paired_delta_mean_pp=float(np.mean(deltas)), paired_delta_sample_std_pp=float(np.std(deltas, ddof=1)),
            paired_deltas_pp=deltas,
            seeds_below_full=int(sum(d < -1e-9 for d in deltas)),
            seeds_above_full=int(sum(d > 1e-9 for d in deltas)),
            seeds_equal_full=int(sum(abs(d) <= 1e-9 for d in deltas)),
        ))
    return rows


def plots(aggregates, histories):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    positions = np.arange(8)
    for phase, label, color, offset in [
        ("historical", "Original 42/43/44", "#537c9b", -.22),
        ("replication", "New 47/48/49", "#c97f35", 0),
        ("combined", "All six seeds", "#3c946e", .22),
    ]:
        part = [r for r in aggregates if r["phase"] == phase]
        axes[0].bar(positions + offset, [100*r["macro_f1_mean"] for r in part], width=.21,
                    yerr=[100*r["macro_f1_sample_std"] for r in part], color=color, capsize=2, label=label)
        axes[1].errorbar(positions + offset, [r["paired_delta_mean_pp"] for r in part],
                         yerr=[r["paired_delta_sample_std_pp"] for r in part], color=color,
                         fmt="o", capsize=3, label=label)
    axes[0].set(ylabel="Validation Macro-F1 (%)", ylim=(84, 91), title="Mean and sample SD across training seeds")
    axes[1].set(ylabel="Macro-F1 change vs full A (percentage points)", title="Paired differences; below zero = ablation worse")
    axes[1].axhline(0, color="black", linewidth=.8)
    for ax in axes:
        ax.set_xticks(positions, GROUPS);ax.set_xlabel("Group");ax.grid(axis="y", alpha=.2);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(OUTPUT / "replication_comparison.png", dpi=180);plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), sharex=True)
    for ax, group in zip(axes.flat, "EFGH"):
        for compared, color in [("A", "#2369a8"), (group, "#d87516")]:
            matrix = np.array([[r["val_macro_f1"] for r in histories[compared, seed]] for seed in OLD_SEEDS + NEW_SEEDS])
            mean, std = 100*matrix.mean(axis=0), 100*matrix.std(axis=0, ddof=1)
            ax.plot(range(1, 21), mean, label=compared, color=color)
            ax.fill_between(range(1, 21), mean-std, mean+std, color=color, alpha=.12)
        ax.set(title=f"A vs {group}: six seeds", xlabel="Epoch", ylabel="Validation Macro-F1 (%)")
        ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUTPUT / "six_seed_ablation_curves.png", dpi=180);plt.close(fig)


def report(aggregates, records, max_error):
    by_phase = {phase: [r for r in aggregates if r["phase"] == phase]
                for phase in ["historical", "replication", "combined"]}
    lines = ["# 原完整模型消融复跑与六种子汇总", "",
             "本轮直接使用原版model.py和run_experiments.py，未采用重构版、CLS、位置缩放或注意力池化。",
             "固定新增种子47、48、49，八组各完整训练20轮，共新增24次训练；合并原种子42、43、44，共48份运行、960轮日志。",
             "原模型A为两层、128维、四头、FFN256、ReLU、Post-LN、均值池化；AdamW学习率0.001、Dropout0.2、衰减0.01、标签平滑0.1、batch128、最大长度40、梯度裁剪1.0。",
             "按验证Macro-F1最高选择各组自己的最佳轮次，同分取较低普通验证CE。数据、词表、配置及种子计划在读取本轮结果前固定。", "",
             "## 三个阶段的验证结果", "",
             "下表Macro-F1为均值±样本标准差；差值为消融组相对同种子完整A的均值，单位为百分点。", "",
             "| 组别 | 配置 | 原三种子Macro-F1 | 新三种子Macro-F1 | 六种子Macro-F1 | 六种子相对A | 低于A的次数 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for index, group in enumerate(GROUPS):
        old, new, full = [by_phase[p][index] for p in ["historical", "replication", "combined"]]
        scores = [f"{r['macro_f1_mean']:.2%} ± {r['macro_f1_sample_std']:.2%}" for r in [old,new,full]]
        lines.append(f"| {group} | {NAMES[group]} | " + " | ".join(scores) +
                     f" | {full['paired_delta_mean_pp']:+.2f} | {full['seeds_below_full']}/6 |")
    lines += ["", "## 新种子逐次差值", "",
              "| 组别 | 47相对A | 48相对A | 49相对A | 最佳轮次47/48/49 |", "|---|---:|---:|---:|---|"]
    for r in by_phase["replication"]:
        group=r["group"]
        lines.append(f"| {group} | " + " | ".join(f"{v:+.2f}" for v in r["paired_deltas_pp"]) +
                     " | " + "/".join(str(records[group,s]["best_epoch"]) for s in NEW_SEEDS) + " |")
    old_a, new_a, full_a = [by_phase[p][0] for p in ["historical", "replication", "combined"]]
    consistent = [r["group"] for r in by_phase["combined"] if r["group"] in "EFGH" and r["seeds_below_full"] == 6]
    negative_mean = [r["group"] for r in by_phase["combined"] if r["group"] in "EFGH" and r["paired_delta_mean_pp"] < 0]
    lines += ["", "## 结果解释", "",
              f"完整A的Macro-F1均值，原三种子为{old_a['macro_f1_mean']:.2%}，新三种子为{new_a['macro_f1_mean']:.2%}，六种子为{full_a['macro_f1_mean']:.2%}。新种子与原种子不是相同初值，均值差异反映训练随机性，不是代码改进。",
              "六种子中平均低于完整A的结构消融组：" + ("、".join(negative_mean) if negative_mean else "无") + "。",
              "六个种子全部低于完整A的结构消融组：" + ("、".join(consistent) if consistent else "无") + "。",
              "逐种子方向、配对差值标准差都保留在comparison.csv。均值略低不等同于稳定或显著收益；未作统计显著性检验。",
              "同配置、同种子且确定性环境不变，重跑应复现。不能反复换种子，只保留符合预期的结果；本轮保留全部24次新运行并与原24次合并。",
              "B是Adam与AdamW在相同非零衰减系数下的优化策略对照，包含耦合/解耦衰减机制差异；C只去Dropout，D只去衰减，E/F/G/H分别去位置/改单头/去残差/去LayerNorm。",
              "全部六种子共用原开发验证划分，不能称为六个独立测试集。原测试没有重新推理，旧测试分数属于旧锁定权重。", "",
              "## 图表", "", "![原三种子、新三种子和六种子对比](replication_comparison.png)", "",
              "![六种子结构消融曲线](six_seed_ablation_curves.png)", "",
              "## 复现与核对", "",
              "```powershell", ".\\.venv\\Scripts\\python.exe -u run_original_ablation_repeat.py",
              ".\\.venv\\Scripts\\python.exe summarize_original_ablation_repeat.py", "```", "",
              f"已重放全部48份最佳权重并核对配置、数据指纹、公共初始化、20轮日志、最佳轮次、普通验证CE和逐样本预测；最大CE误差{max_error:.3g}。",
              "本轮新日志、配置和预测归档于本目录seed_47/48/49，完整新权重存于protocol.json的weights_root（默认D盘）。",
              "artifact_manifest.json记录全部权重SHA-256与位置。旧版代码与旧测试锁定/指标哈希保持不变。",
              "comparison.csv保存三个阶段的Accuracy、Precision、Recall、F1、Macro-F1、CE及配对差值；per_seed.csv保留全部48次指标。"]
    (OUTPUT / "原模型消融复跑结果.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    protocol = json.loads((OUTPUT / "protocol.json").read_text(encoding="utf-8"))
    new_results = json.loads((OUTPUT / "all_results.json").read_text(encoding="utf-8"))
    assert len(new_results) == 24
    assert {(r["config"]["group"],r["config"]["seed"]) for r in new_results} == {(g,s) for g in GROUPS for s in NEW_SEEDS}
    for name, expected in {**protocol["old_test_sha256"], **protocol["unchanged_source_sha256"]}.items():
        assert digest(ROOT/name)==expected
    large = Path(protocol["weights_root"])
    prepared = ROOT / "data/prepared"
    fingerprint=hashlib.sha256()
    for filename in ["train.npz","val.npz","vocab.json","splits.json"]:
        fingerprint.update((prepared/filename).read_bytes())
    assert fingerprint.hexdigest()==protocol["data_fingerprint"]
    with np.load(prepared / "val.npz") as saved:
        x_np,y_np,row_ids = saved["x"].copy(),saved["y"].copy(),saved["source_row_id"].copy()
    torch.set_num_threads(4);seed_everything(42)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x,y=torch.from_numpy(x_np).to(device),torch.from_numpy(y_np).to(device)
    records={};histories={};rows=[];manifest=[];errors=[]
    for seed in OLD_SEEDS + NEW_SEEDS:
        for base in configurations():
            group=base.group
            directory=(ROOT/"results_final_ls01" if seed in OLD_SEEDS else large)/f"seed_{seed}"/group
            result=json.loads((directory/"metrics.json").read_text(encoding="utf-8"))
            history=json.loads((directory/"history.json").read_text(encoding="utf-8"))
            expected=asdict(replace(base,seed=seed,label_smoothing=.1))
            assert result["config"]==expected and result["data_fingerprint"]==protocol["data_fingerprint"]
            assert not result["test_evaluated"] and result["epochs_completed"]==len(history)==20
            assert [r["epoch"] for r in history]==list(range(1,21))
            assert history==[json.loads(line) for line in (directory/"history.jsonl").read_text(encoding="utf-8").splitlines()]
            best=max(history,key=lambda r:(r["val_macro_f1"],-r["val_loss"]))
            assert best["epoch"]==result["best_epoch"]
            checkpoint=torch.load(directory/"best.pt",map_location=device,weights_only=True)
            assert checkpoint["config"]==expected and checkpoint["epoch"]==result["best_epoch"]
            assert checkpoint["data_fingerprint"]==protocol["data_fingerprint"]
            seed_everything(seed)
            model=SentimentTransformer(checkpoint["vocab_size"],**expected).to(device)
            assert common_initialization_hash(model)==result["initial_common_parameter_sha256"]
            model.load_state_dict(checkpoint["model_state"])
            replay,pred,prob=evaluate(model,x,y,128,nn.CrossEntropyLoss())
            errors.append(abs(replay["loss"]-result["validation"]["loss"]))
            assert errors[-1]<1e-6
            assert abs(replay["loss"]-best["val_loss"])<1e-6
            with np.load(directory/"val_predictions.npz") as p:
                np.testing.assert_array_equal(p["source_row_id"],row_ids)
                np.testing.assert_array_equal(p["y_true"],y_np)
                np.testing.assert_array_equal(p["y_pred"],pred)
                np.testing.assert_allclose(p["positive_probability"],prob,rtol=1e-5,atol=1e-6)
                recomputed=metrics(y_np,p["y_pred"])
            for key in SCORE_KEYS:
                assert abs(replay[key]-result["validation"][key])<1e-6
                if key!="loss":assert abs(recomputed[key]-result["validation"][key])<1e-12
            records[group,seed]=result;histories[group,seed]=history
            assert result["initial_common_parameter_sha256"]==records["A",seed]["initial_common_parameter_sha256"]
            rows.append(dict(group=group,name=NAMES[group],seed=seed,phase="historical" if seed in OLD_SEEDS else "replication",
                             best_epoch=result["best_epoch"],**{key:result["validation"][key] for key in SCORE_KEYS},
                             final_macro_f1=history[-1]["val_macro_f1"],epochs=20,parameters=result["parameter_count"]))
            if seed in NEW_SEEDS:
                local=OUTPUT/f"seed_{seed}"/group;local.mkdir(parents=True,exist_ok=True)
                for filename in ["config.json","history.json","history.jsonl","metrics.json","val_predictions.npz"]:
                    shutil.copy2(directory/filename,local/filename)
            manifest.append(dict(group=group,seed=seed,checkpoint=str(directory/"best.pt"),sha256=digest(directory/"best.pt")))
            print(f"VERIFIED {group}/{seed}: {replay['macro_f1']:.4f}",flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(OUTPUT/"per_seed.csv",index=False,encoding="utf-8-sig")
    aggregates=[]
    for phase,seeds in [("historical",OLD_SEEDS),("replication",NEW_SEEDS),("combined",OLD_SEEDS+NEW_SEEDS)]:
        aggregates+=aggregate(frame,records,phase,seeds)
    pd.DataFrame(aggregates).to_csv(OUTPUT/"comparison.csv",index=False,encoding="utf-8-sig")
    write_json(OUTPUT/"summary.json",dict(groups=aggregates,new_training_runs=24,verified_runs=48,
                                         new_training_seeds=NEW_SEEDS,combined_training_seeds=OLD_SEEDS+NEW_SEEDS,
                                         max_replay_ce_error=max(errors),test_evaluated=False))
    write_json(OUTPUT/"artifact_manifest.json",dict(checkpoints=manifest,verified_runs=48))
    plots(aggregates,histories);report(aggregates,records,max(errors))
    print(pd.DataFrame(aggregates)[["phase","group","macro_f1_mean","paired_delta_mean_pp","seeds_below_full"]].to_string(index=False))


if __name__=="__main__":main()
