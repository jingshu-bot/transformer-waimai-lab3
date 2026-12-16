"""Replay saved best checkpoints and summarize the new study honestly."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import ROOT
from model import Classifier
from train import DEFAULT,CHANGES,evaluate,scores,save,seed_all

NAMES={'A':'完整模型','B':'Adam','C':'关闭Dropout','D':'关闭权重衰减','E':'去位置编码',
       'F':'单头注意力','G':'去残差','H':'去LayerNorm'}


def main():
    output=ROOT/'rebuild/results'
    metadata=json.loads((output/'data_manifest.json').read_text(encoding='utf-8'))
    vocab=json.loads((output/'vocab.json').read_text(encoding='utf-8'))
    # Rebuild validation encodings independently from the frozen train vocabulary.
    from data import tokenize
    validation=[json.loads(line) for line in (ROOT/'data/prepared/val.jsonl').read_text(encoding='utf-8').splitlines()]
    sequences=[]
    for row in validation:
        ids=[vocab.get(w,1) for w in tokenize(row['review'])[:40]] or [1]
        sequences.append(ids+[0]*(40-len(ids)))
    torch.set_num_threads(4);seed_all(42)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    x=torch.tensor(sequences,device=device);y=torch.tensor([r['label'] for r in validation],device=device)
    records={};histories={};rows=[]
    for seed in [42,43,44]:
        for group in CHANGES:
            directory=output/f'seed_{seed}'/group
            run=json.loads((directory/'metrics.json').read_text(encoding='utf-8'))
            history=json.loads((directory/'history.json').read_text(encoding='utf-8'))
            assert run['config']=={**DEFAULT,**CHANGES[group],'seed':seed}
            assert run['fingerprint']==metadata['fingerprint'] and not run['test_evaluated']
            assert len(history)==run['epochs_completed']
            assert [r['epoch'] for r in history]==list(range(1,len(history)+1))
            best=max(history,key=lambda r:(r['val_macro_f1'],-r['val_loss']))
            assert best['epoch']==run['best_epoch']
            checkpoint=torch.load(directory/'best.pt',map_location=device,weights_only=True)
            assert checkpoint['epoch']==run['best_epoch']
            model=Classifier(len(vocab),run['config']).to(device);model.load_state_dict(checkpoint['state'])
            replay,logits=evaluate(model,x,y)
            assert abs(replay['loss']-run['validation']['loss'])<1e-6
            with np.load(directory/'validation_predictions.npz') as saved:
                np.testing.assert_array_equal(saved['y_true'],y.cpu().numpy())
                np.testing.assert_array_equal(saved['source_row_id'],metadata['val_row_ids'])
                np.testing.assert_allclose(saved['logits'],logits,rtol=1e-5,atol=1e-6)
                independent=scores(saved['y_true'],saved['logits'].argmax(-1))
                assert abs(independent['macro_f1']-run['validation']['macro_f1'])<1e-12
            if group!='A':assert run['shared_initial_hash']==records['A',seed]['shared_initial_hash']
            records[group,seed]=run;histories[group,seed]=history
            rows.append(dict(group=group,name=NAMES[group],seed=seed,best_epoch=run['best_epoch'],
                             epochs_completed=run['epochs_completed'],updates=run['updates'],
                             **{k:run['validation'][k] for k in ['accuracy','precision','recall','f1','macro_f1','loss']},
                             parameters=run['parameter_count'],training_seconds=run['training_seconds']))
            print(f'VERIFIED {group}/{seed}',flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(output/'per_seed.csv',index=False,encoding='utf-8-sig')
    aggregate=[]
    for group in CHANGES:
        part=frame[frame.group==group]
        delta=[100*(records[group,s]['validation']['macro_f1']-records['A',s]['validation']['macro_f1']) for s in [42,43,44]]
        aggregate.append(dict(group=group,name=NAMES[group],
                              **{key+suffix:float(part[key].mean() if suffix=='_mean' else part[key].std(ddof=1))
                                 for key in ['accuracy','precision','recall','f1','macro_f1','loss']
                                 for suffix in ['_mean','_std']},delta_vs_A_pp=float(np.mean(delta)),
                              paired_deltas_pp=delta,best_epochs=part.best_epoch.tolist()))
    pd.DataFrame(aggregate).to_csv(output/'comparison.csv',index=False,encoding='utf-8-sig')
    save(output/'summary.json',dict(groups=aggregate,seeds=[42,43,44],test_evaluated=False,verified_runs=24))
    plt.rcParams.update({'axes.grid':True,'grid.alpha':0.2,'font.size':10})
    for metric,label,filename in [('val_loss','Ordinary validation cross-entropy','validation_loss.png'),
                                  ('val_macro_f1','Validation Macro-F1','validation_macro_f1.png'),
                                  ('gradient_norm_mean','Mean pre-clipping gradient L2','gradients.png')]:
        fig,axes=plt.subplots(2,2,figsize=(11,7))
        for ax,group in zip(axes.flat,['E','F','G','H']):
            for g in ['A',group]:
                # Plot all stopped histories; no invented continuation after early stop.
                for seed in [42,43,44]:
                    history=histories[g,seed]
                    ax.plot([r['epoch'] for r in history],[r[metric] for r in history],
                            color='#2369A8' if g=='A' else '#D87516',alpha=0.55,
                            label=f'{g} seed {seed}')
            ax.set(title=f'A vs {group}',xlabel='Epoch',ylabel=label);ax.legend(fontsize=7,ncol=2)
            if metric=='gradient_norm_mean':ax.set_yscale('log')
        fig.tight_layout();fig.savefig(output/filename,dpi=160);plt.close(fig)
    lines=['# 重构版实验结果','',
           '本版重新实现模型、训练与验证流程，未调用旧版训练模块。使用相同自然训练/验证划分，训练词表独立重建。',
           '四层编码器、128维、4头、FFN256、GELU、可学习CLS分类头，位置系数0.1。学习率0.0003、5% warmup后余弦衰减、Dropout0.1、标签平滑0.1、AdamW衰减0.01。',
           '最多30轮，验证Macro-F1最高选模，同分取较低普通验证CE；连续5轮无改善早停。各组训练预算上限相同，实际停止轮次可以不同。',
           '同名公共参数以固定种子和参数名称独立初始化，移除归一化不会改变后续权重初值。各组每轮数据顺序一致。','',
           '| 组别 | 配置 | Accuracy | Precision | Recall | F1 | Macro-F1 ± 样本标准差 | 相对A百分点 |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in aggregate:
        lines.append(f"| {r['group']} | {r['name']} | "+' | '.join(f"{r[k+'_mean']:.2%}" for k in ['accuracy','precision','recall','f1'])+
                     f" | {r['macro_f1_mean']:.2%} ± {r['macro_f1_std']:.2%} | {r['delta_vs_A_pp']:+.2f} |")
    lines+=['','Precision、Recall、F1以1为正类。所有数值来自验证集，三个种子共用同一划分，不是三个独立测试集。',
            '八组只修改配置中预先指定的一项。B保留相同衰减系数，但Adam与AdamW衰减机制不同。',
            '消融结果不预设排序：差异小、方向不一致或移除后提高时如实记录。未做显著性检验，不把验证提升表述为泛化提升。',
            '旧独立测试集不参与本版训练和选模，旧版88.73%测试准确率不属于本版。',
            '','![验证损失](validation_loss.png)','','![Macro-F1](validation_macro_f1.png)','','![裁剪前梯度](gradients.png)','',
            'protocol.json、data_manifest.json、environment.json保存配方、数据来源与代码指纹。每个种子/组目录保存配置、完整日志、最佳权重和逐样本验证logits。',
            '已逐一复核24份配置、公共初始化、完整日志、最佳轮次、预测与权重重放的普通交叉熵。']
    (output/'重构实验结果.md').write_text('\n'.join(lines),encoding='utf-8')
    print(pd.DataFrame(aggregate)[['group','accuracy_mean','macro_f1_mean','macro_f1_std','delta_vs_A_pp']].to_string(index=False))


if __name__=='__main__':main()
