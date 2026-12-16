"""Round-level outcome, including unsuccessful search and matched consistency controls."""
import json
import hashlib
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from search import LOCAL,data,evaluate
from search_model import ResearchClassifier
from train import save,seed_all
from data import ROOT


def main():
    confirmation=json.loads((LOCAL/'consistency_confirmation.json').read_text(encoding='utf-8'))
    controls=json.loads((LOCAL/'consistency_controls.json').read_text(encoding='utf-8'))
    screen=json.loads((LOCAL/'consistency_screen.json').read_text(encoding='utf-8'))
    unique={r['folder']:r for r in confirmation['results']+controls+screen['results']}
    records=[];torch.set_num_threads(4);seed_all(42)
    for folder,r in unique.items():
        arrays,vocab,fingerprint,ids=data(r['config']['min_freq'])
        assert fingerprint==r['fingerprint']
        ckpt=torch.load(Path(folder)/'best.pt',map_location='cuda',weights_only=True)
        model=ResearchClassifier(len(vocab),r['config']).cuda();model.load_state_dict(ckpt['state'])
        score,logits=evaluate(model,torch.from_numpy(arrays['val'][0]).cuda(),torch.from_numpy(arrays['val'][1]).cuda())
        assert abs(score['loss']-r['validation']['loss'])<1e-6
        assert abs(score['macro_f1']-r['validation']['macro_f1'])<1e-12
        with np.load(Path(folder)/'predictions.npz') as saved:
            np.testing.assert_allclose(saved['logits'],logits,rtol=1e-5,atol=1e-6)
            np.testing.assert_array_equal(saved['row_ids'],ids)
        print('VERIFIED',folder,flush=True)
    for kind,runs in [('control',controls),('consistency_ema',confirmation['results'])]:
        for r in runs:
            records.append(dict(kind=kind,seed=r['config']['seed'],**{k:r['validation'][k] for k in
                                    ['accuracy','precision','recall','f1','macro_f1','loss']},folder=r['folder']))
    frame=pd.DataFrame(records);frame.to_csv(LOCAL/'consistency_matched_comparison.csv',index=False,encoding='utf-8-sig')
    aggs=[]
    for kind in ['control','consistency_ema']:
        p=frame[frame.kind==kind]
        aggs.append(dict(kind=kind,**{k+suffix:float(p[k].mean() if suffix=='_mean' else p[k].std(ddof=1))
                                    for k in ['accuracy','recall','macro_f1','loss'] for suffix in ['_mean','_std']}))
    deltas=[]
    for seed in [42,43,44]:
        a=next(r for r in controls if r['config']['seed']==seed)
        b=next(r for r in confirmation['results'] if r['config']['seed']==seed)
        assert a['initial_hash']==b['initial_hash']
        difference={k for k in a['config'] if a['config'][k]!=b['config'][k]}
        assert difference=={'rdrop_alpha','ema_decay'}
        deltas.append(100*(b['validation']['macro_f1']-a['validation']['macro_f1']))
    protocol=json.loads((LOCAL/'protocol.json').read_text(encoding='utf-8'))
    for name,digest in protocol['old_test_hashes'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    save(LOCAL/'round_summary.json',dict(architecture_search_new_runs=37,consistency_new_runs=8,
                                       total_new_trainings=45,consistency=aggs,
                                       consistency_paired_deltas_pp=deltas,
                                       targets_achieved=False,test_evaluated=False,
                                       full_logs_and_weights='D:/CodexTaskCache/lab3-search-20261217'))
    lines=['# 持续重构实验本轮汇总','',
           '本轮完成45次新增训练：12个完整配方初筛、前两名各补两个种子确认、所选配方21次消融；另有一致性/EMA的三项初筛、两次确认和三个匹配对照。全部配方和阶段筛选结果保留。',
           '目标暂以提高完整模型验证表现、检验消融稳定性为依据。没有收到同学代码或用户明确数值门槛，不能声称已复现其结果。',
           '', '## 结构与训练配方筛选', '',
           '[完整配方搜索、确认及八组消融结果](配方搜索结果.md)。',
           '该轮三种子完整模型平均验证Macro-F1为88.24%，没有超过前轮重构的88.42%，也没有超过更早M模型三种子的88.95%。不是成功提升。',
           '单头平均仍略高，其他因素效果也未表现出全部稳定降分，不能挑选期望排序来宣称组件有效。',
           '', '## 一致性正则化与权重平均', '',
           'R-Drop式一致性约束：同一批数据两次不同Dropout前向，各计算分类CE并求均值，再增加对称KL约束，系数0.5。',
           'EMA：每次参数更新后进行指数滑动平均，目标衰减0.99，并在早期缩短平均窗口；启用时只按EMA权重选模，不在原始和EMA权重之间根据验证结果二次选择。',
           '两项与其组合在种子42筛选，选中组合T03，再补43、44。以下匹配对照仅关闭一致性和EMA，结构、数据和其他超参数不变。','',
           '| 配置 | Accuracy均值 | 正类Recall均值 | Macro-F1均值±样本标准差 |',
           '|---|---:|---:|---:|']
    for r in aggs:lines.append(f"| {r['kind']} | {r['accuracy_mean']:.2%} | {r['recall_mean']:.2%} | {r['macro_f1_mean']:.2%} ± {r['macro_f1_std']:.2%} |")
    lines+=['', '相对匹配对照的逐种子Macro-F1差值：'+'、'.join(f'{v:+.2f}' for v in deltas)+' 个百分点。',
            'T03三种子均值88.59%，仍未超过此前M模型三种子的88.95%。分数相近且共用同一开发验证集，不据此宣称泛化提高。',
            '', '## 结论与下一步所需信息','',
            '本轮没有达到更高性能与稳定全组件消融的目标。继续盲目扫描同一验证集会增加选择偏差，不能保证获得真实收益。',
            '若要复现同学的效果，需要其完整代码/配置及结果，至少包括清洗与划分种子、训练词表范围、层数/头数/池化、学习率调度/正则化、选轮次规则、各组指标与曲线，并明确其使用验证还是测试。',
            '需要明确希望达到的Accuracy/Macro-F1门槛，以及“消融做得好”指均值降分还是多种子方向一致。不能把仅有预期排序作为成功条件。',
            '原始标签、原划分和旧测试评估保持原值，没有读取测试样本或重新测试。新增权重、日志、配置和预测位于D盘；本项目保存协议和所有指标，避免C盘空间耗尽。',
            '本轮并未采用任何外部预训练语言模型或框架高层Transformer封装。']
    (LOCAL/'本轮重构总结果.md').write_text('\n'.join(lines),encoding='utf-8')
    print(pd.DataFrame(aggs).to_string(index=False));print('Paired deltas',deltas)


if __name__=='__main__':main()
