"""Audit the second original-model replication and pool nine paired seeds."""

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
from run_original_ablation_repeat import ROOT, digest
from summarize_original_ablation_repeat import aggregate, GROUPS, SCORE_KEYS
from summarize_results import NAMES


OUTPUT = ROOT / "results_original_ablation_repeat_50_52"
BATCHES = {"original": [42,43,44], "repeat_1": [47,48,49], "repeat_2": [50,51,52]}
ALL_SEEDS = [s for seeds in BATCHES.values() for s in seeds]


def phase_for(seed):
    return next(name for name,seeds in BATCHES.items() if seed in seeds)


def verify(protocol):
    for name,expected in {**protocol["old_test_sha256"],**protocol["unchanged_source_sha256"]}.items():
        assert digest(ROOT/name)==expected
    sources={int(seed):Path(folder) for seed,folder in protocol["historical_sources"].items()}
    sources.update({s:Path(protocol["weights_root"])/f"seed_{s}" for s in protocol["new_training_seeds"]})
    assert list(sources)==ALL_SEEDS and protocol["new_training_seeds"]==BATCHES["repeat_2"]
    prepared=ROOT/"data/prepared"
    fingerprint=hashlib.sha256()
    for name in ["train.npz","val.npz","vocab.json","splits.json"]:
        fingerprint.update((prepared/name).read_bytes())
    assert fingerprint.hexdigest()==protocol["data_fingerprint"]
    new_results=json.loads((OUTPUT/"all_results.json").read_text(encoding="utf-8"))
    assert len(new_results)==24
    assert {(r['config']['group'],r['config']['seed']) for r in new_results}=={(g,s) for g in GROUPS for s in BATCHES['repeat_2']}
    with np.load(prepared/"val.npz") as p:
        x_np,y_np,row_ids=p['x'].copy(),p['y'].copy(),p['source_row_id'].copy()
    torch.set_num_threads(4);seed_everything(42)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    x,y=torch.from_numpy(x_np).to(device),torch.from_numpy(y_np).to(device)
    rows=[];records={};histories={};manifest=[];errors=[]
    for seed in ALL_SEEDS:
        for base in configurations():
            group=base.group;folder=sources[seed]/group
            result=json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
            history=json.loads((folder/'history.json').read_text(encoding='utf-8'))
            expected=asdict(replace(base,seed=seed,label_smoothing=.1))
            assert result['config']==expected and result['data_fingerprint']==protocol['data_fingerprint']
            assert not result['test_evaluated'] and result['epochs_completed']==len(history)==20
            assert [r['epoch'] for r in history]==list(range(1,21))
            assert history==[json.loads(line) for line in (folder/'history.jsonl').read_text(encoding='utf-8').splitlines()]
            best=max(history,key=lambda r:(r['val_macro_f1'],-r['val_loss']))
            assert best['epoch']==result['best_epoch']
            checkpoint=torch.load(folder/'best.pt',map_location=device,weights_only=True)
            assert checkpoint['config']==expected and checkpoint['epoch']==result['best_epoch']
            assert checkpoint['data_fingerprint']==protocol['data_fingerprint']
            seed_everything(seed)
            model=SentimentTransformer(checkpoint['vocab_size'],**expected).to(device)
            assert common_initialization_hash(model)==result['initial_common_parameter_sha256']
            model.load_state_dict(checkpoint['model_state'])
            score,pred,prob=evaluate(model,x,y,128,nn.CrossEntropyLoss())
            errors.append(abs(score['loss']-result['validation']['loss']))
            assert errors[-1]<1e-6 and abs(score['loss']-best['val_loss'])<1e-6
            with np.load(folder/'val_predictions.npz') as saved:
                np.testing.assert_array_equal(saved['source_row_id'],row_ids)
                np.testing.assert_array_equal(saved['y_true'],y_np)
                np.testing.assert_array_equal(saved['y_pred'],pred)
                np.testing.assert_allclose(saved['positive_probability'],prob,rtol=1e-5,atol=1e-6)
                recomputed=metrics(y_np,saved['y_pred'])
            for key in SCORE_KEYS:
                assert abs(score[key]-result['validation'][key])<1e-6
                if key!='loss':assert abs(recomputed[key]-result['validation'][key])<1e-12
            records[group,seed]=result;histories[group,seed]=history
            assert result['initial_common_parameter_sha256']==records['A',seed]['initial_common_parameter_sha256']
            rows.append(dict(group=group,name=NAMES[group],seed=seed,phase=phase_for(seed),best_epoch=result['best_epoch'],
                             **{key:result['validation'][key] for key in SCORE_KEYS},epochs=20,
                             final_macro_f1=history[-1]['val_macro_f1'],parameters=result['parameter_count']))
            if seed in BATCHES['repeat_2']:
                dest=OUTPUT/f'seed_{seed}'/group;dest.mkdir(parents=True,exist_ok=True)
                for name in ['config.json','history.json','history.jsonl','metrics.json','val_predictions.npz']:
                    shutil.copy2(folder/name,dest/name)
            manifest.append(dict(group=group,seed=seed,checkpoint=str(folder/'best.pt'),sha256=digest(folder/'best.pt')))
            print(f"VERIFIED {group}/{seed}: Macro-F1 {score['macro_f1']:.4f}",flush=True)
    return pd.DataFrame(rows),records,histories,manifest,max(errors)


def plots(aggregates,histories):
    phases=[('original','Original 42/43/44','#537c9b',-.27),
            ('repeat_1','Previous 47/48/49','#c97f35',-.09),
            ('repeat_2','New 50/51/52','#925eab',.09),
            ('combined','All nine seeds','#3c946e',.27)]
    fig,axes=plt.subplots(1,2,figsize=(13.5,4.8));x=np.arange(8)
    for phase,label,color,offset in phases:
        part=[r for r in aggregates if r['phase']==phase]
        axes[0].bar(x+offset,[100*r['macro_f1_mean'] for r in part],width=.17,
                    yerr=[100*r['macro_f1_sample_std'] for r in part],capsize=2,color=color,label=label)
        axes[1].errorbar(x+offset,[r['paired_delta_mean_pp'] for r in part],
                         yerr=[r['paired_delta_sample_std_pp'] for r in part],fmt='o',capsize=2,color=color,label=label)
    axes[0].set(title='Mean and sample SD across training seeds',ylabel='Validation Macro-F1 (%)',ylim=(84,91))
    axes[1].set(title='Paired changes vs full A; mean and sample SD',ylabel='Macro-F1 change (percentage points)')
    axes[1].axhline(0,color='black',linewidth=.8)
    for ax in axes:
        ax.set_xticks(x,GROUPS);ax.set_xlabel('Group');ax.grid(axis='y',alpha=.2);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(OUTPUT/'nine_seed_comparison.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11.5,7.5))
    for ax,group in zip(axes.flat,'EFGH'):
        for g,color in [('A','#2369a8'),(group,'#d87516')]:
            values=100*np.array([[r['val_macro_f1'] for r in histories[g,s]] for s in ALL_SEEDS])
            mean,std=values.mean(0),values.std(0,ddof=1)
            ax.plot(range(1,21),mean,color=color,label=g)
            ax.fill_between(range(1,21),mean-std,mean+std,color=color,alpha=.12)
        ax.set(title=f'A vs {group}: nine seeds',xlabel='Epoch',ylabel='Validation Macro-F1 (%)')
        ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUTPUT/'nine_seed_curves.png',dpi=180);plt.close(fig)


def report(aggregates,records,max_error):
    lookup={(r['phase'],r['group']):r for r in aggregates}
    lines=['# 原模型种子50/51/52复跑与九种子汇总','',
           '本轮沿用原版model.py和run_experiments.py，新增种子50、51、52，八组各完整训练20轮，新增24次训练。',
           '原42/43/44、上一批47/48/49和本批50/51/52分开报告，并合并为九种子共72份运行、1440轮日志。',
           '固定训练与验证划分、词表、模型及超参数；各次按自身最佳验证Macro-F1选轮次，同分取较低普通CE。',
           'A为两层、128维、四头、FFN256、ReLU、Post-LN、均值池化；AdamW学习率0.001、衰减0.01、Dropout0.2、标签平滑0.1、batch128、梯度裁剪1.0。','',
           '## 三批结果与合并结果','',
           '| 组别 | 配置 | 原三种子Macro-F1 | 上批三种子Macro-F1 | 本批三种子Macro-F1 | 九种子Macro-F1±样本标准差 | 相对A百分点 | 低于A次数 |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for g in GROUPS:
        old,prior,new,combined=[lookup[p,g] for p in ['original','repeat_1','repeat_2','combined']]
        lines.append(f"| {g} | {NAMES[g]} | {old['macro_f1_mean']:.2%} | {prior['macro_f1_mean']:.2%} | {new['macro_f1_mean']:.2%} | "
                     f"{combined['macro_f1_mean']:.2%} ± {combined['macro_f1_sample_std']:.2%} | {combined['paired_delta_mean_pp']:+.2f} | {combined['seeds_below_full']}/9 |")
    lines+=['','## 新种子的逐次差值','',
            '| 配置 | 50相对A | 51相对A | 52相对A | 最佳轮次50/51/52 |','|---|---:|---:|---:|---|']
    for g in GROUPS:
        r=lookup['repeat_2',g]
        lines.append(f'| {g} | '+' | '.join(f'{d:+.2f}' for d in r['paired_deltas_pp'])+' | '+
                     '/'.join(str(records[g,s]['best_epoch']) for s in BATCHES['repeat_2'])+' |')
    old_a,prior_a,new_a,total_a=[lookup[p,'A'] for p in ['original','repeat_1','repeat_2','combined']]
    all_down=[s for s in ALL_SEEDS if all(records[g,s]['validation']['macro_f1']<records['A',s]['validation']['macro_f1'] for g in 'EFGH')]
    stable=[g for g in 'EFGH' if lookup['combined',g]['seeds_below_full']==9]
    lines+=['','## 能得出的结论','',
            f"本批完整A验证Macro-F1为{new_a['macro_f1_mean']:.2%}，相对上一批均值变化{100*(new_a['macro_f1_mean']-prior_a['macro_f1_mean']):+.2f}个百分点；相对原三种子变化{100*(new_a['macro_f1_mean']-old_a['macro_f1_mean']):+.2f}个百分点。九种子完整A均值为{total_a['macro_f1_mean']:.2%}。",
            '本批没有模型或训练方法改进，批次间差异来自不同训练种子，不能把换种子后的分数变化当作改进收益。',
            '九个种子中四项结构消融E/F/G/H同时低于完整A的种子：'+('、'.join(map(str,all_down)) if all_down else '无')+'。',
            '九次全部低于完整A的结构消融组：'+('、'.join(stable) if stable else '无')+'。',
            '均值方向、逐种子方向和配对差值波动需一起看。报告全部批次，不能从九个种子中挑三次有利结果代替预先固定的批次。',
            'B比较Adam与AdamW在相同非零衰减系数下的整体策略，衰减机制也不同；C去Dropout、D去衰减、E去位置、F改单头、G去残差、H去LayerNorm。',
            '这些是同一开发验证集上的训练随机性复验，未做显著性检验，不能当作九个独立泛化测试。旧测试没有重新评估。','',
            '## 图表','', '![三批与九种子合并对照](nine_seed_comparison.png)','',
            '![九种子结构消融曲线](nine_seed_curves.png)','',
            '## 核对与复现','',
            f'已重放全部72份最佳权重，核对公共初始化、配置、数据指纹、最佳轮次、全部1440轮日志和逐样本预测，普通验证CE最大误差{max_error:.3g}。',
            '本轮24次新运行的配置、日志和预测归档于seed_50/51/52；完整权重位置和SHA-256记录在artifact_manifest.json。原版模型/训练代码和旧测试文件的哈希均未改变。',
            'comparison.csv包含三个批次及合并九种子的全部指标和配对差值，per_seed.csv保留72次运行。','',
            '```powershell',
            '.\\.venv\\Scripts\\python.exe -u run_original_ablation_repeat.py --seeds 50 51 52 --output results_original_ablation_repeat_50_52 --previous-repeat results_original_ablation_repeat --weights-root D:/CodexTaskCache/lab3-original-repeat-50-52',
            '.\\.venv\\Scripts\\python.exe summarize_original_ablation_repeat_50_52.py','```']
    (OUTPUT/'原模型九种子消融结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    protocol=json.loads((OUTPUT/'protocol.json').read_text(encoding='utf-8'))
    frame,records,histories,manifest,max_error=verify(protocol)
    aggregates=[]
    for phase,seeds in list(BATCHES.items())+[('combined',ALL_SEEDS)]:
        aggregates+=aggregate(frame,records,phase,seeds)
    frame.to_csv(OUTPUT/'per_seed.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(aggregates).to_csv(OUTPUT/'comparison.csv',index=False,encoding='utf-8-sig')
    write_json(OUTPUT/'summary.json',dict(groups=aggregates,new_training_runs=24,verified_runs=72,
                                         combined_training_seeds=ALL_SEEDS,max_replay_ce_error=max_error,test_evaluated=False))
    write_json(OUTPUT/'artifact_manifest.json',dict(checkpoints=manifest,verified_runs=72))
    plots(aggregates,histories);report(aggregates,records,max_error)
    print(pd.DataFrame(aggregates)[['phase','group','macro_f1_mean','paired_delta_mean_pp','seeds_below_full']].to_string(index=False))


if __name__=='__main__':main()
