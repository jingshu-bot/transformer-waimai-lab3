"""Replay and archive all balanced-scale standard-encoder experiments."""
import hashlib,json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import ROOT,tokenize
from train import save,seed_all
from run_standard import LOCAL,LARGE,BASE,ABLATIONS,evaluate
from standard_baseline import StandardClassifier

NAMES={'A':'完整模型','B':'AdamW＋权重衰减','C':'无Dropout','D':'无标签平滑',
       'E':'无位置编码','F':'单头注意力','G':'无残差','H':'无LayerNorm'}


def main():
    protocol=json.loads((LOCAL/'protocol.json').read_text(encoding='utf-8'))
    selection=json.loads((LOCAL/'depth_selection.json').read_text(encoding='utf-8'))
    results=json.loads((LOCAL/'all_results.json').read_text(encoding='utf-8'))
    metadata=json.loads((LOCAL/'data_manifest.json').read_text(encoding='utf-8'))
    vocabulary=json.loads((LOCAL/'vocab.json').read_text(encoding='utf-8'))
    for n,h in protocol['old_test_hashes'].items():assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h
    assert len(selection['results'])==6 and len(results)==24
    assert selection['selected_depth']==max(selection['aggregate'],key=lambda r:(r['macro_f1_mean'],-r['loss_mean']))['depth']
    records={r['folder']:r for r in selection['results']+results}
    assert len(records)==27
    validation=[json.loads(line) for line in (ROOT/'data/prepared/val.jsonl').read_text(encoding='utf-8').splitlines()]
    sequences=[]
    for record in validation:
        ids=[vocabulary.get(w,1) for w in tokenize(record['review'])[:40]] or [1]
        sequences.append(ids+[0]*(40-len(ids)))
    torch.set_num_threads(4);seed_all(42)
    x=torch.tensor(sequences,device='cuda');y=torch.tensor([r['label'] for r in validation],device='cuda')
    manifest=[]
    for folder,result in records.items():
        source=Path(folder);config=result['config']
        history=json.loads((source/'history.json').read_text(encoding='utf-8'))
        assert result['fingerprint']==metadata['fingerprint'] and not result['test_evaluated']
        assert len(history)==result['epochs'] and [r['epoch'] for r in history]==list(range(1,len(history)+1))
        assert max(history,key=lambda r:(r['val_macro_f1'],-r['val_loss']))['epoch']==result['best_epoch']
        checkpoint=torch.load(source/'best.pt',map_location='cuda',weights_only=True)
        assert checkpoint['config']==config and checkpoint['epoch']==result['best_epoch']
        model=StandardClassifier(len(vocabulary),config).cuda();model.load_state_dict(checkpoint['state'])
        assert len(model.blocks)==config['layers']
        assert all(b.residual==config['residual'] for b in model.blocks)
        assert all(isinstance(b.norm_attention,nn.LayerNorm)==config['normalization'] for b in model.blocks)
        score,logits=evaluate(model,x,y)
        for key in ['accuracy','precision','recall','f1','macro_f1','loss']:
            assert abs(score[key]-result['validation'][key])<1e-6
        with np.load(source/'predictions.npz') as saved:
            np.testing.assert_array_equal(saved['row_ids'],metadata['val_row_ids'])
            np.testing.assert_array_equal(saved['y_true'],y.cpu().numpy())
            np.testing.assert_allclose(saved['logits'],logits,rtol=1e-5,atol=1e-6)
        target=LOCAL/'run_records'/source.relative_to(LARGE);target.mkdir(parents=True,exist_ok=True)
        for filename in ['metrics.json','config.json','history.json','predictions.npz']:
            shutil.copy2(source/filename,target/filename)
        manifest.append(dict(folder=folder,checkpoint_sha256=hashlib.sha256((source/'best.pt').read_bytes()).hexdigest()))
        print('VERIFIED',folder,flush=True)
    rows=[];histories={};aggregate=[]
    for result in results:
        group=result['group'];seed=result['config']['seed']
        expected={**BASE,'layers':selection['selected_depth'],'seed':seed,**ABLATIONS[group]}
        assert result['config']==expected
        histories[group,seed]=json.loads((Path(result['folder'])/'history.json').read_text(encoding='utf-8'))
        a=next(r for r in results if r['group']=='A' and r['config']['seed']==seed)
        assert result['shared_initial_hash']==a['shared_initial_hash']
        rows.append(dict(group=group,name=NAMES[group],seed=seed,best_epoch=result['best_epoch'],epochs=result['epochs'],
                         **{k:result['validation'][k] for k in ['accuracy','precision','recall','f1','macro_f1','loss']},
                         final_macro_f1=histories[group,seed][-1]['val_macro_f1'],
                         parameters=result['parameter_count'],folder=result['folder']))
    frame=pd.DataFrame(rows);frame.to_csv(LOCAL/'per_seed.csv',index=False,encoding='utf-8-sig')
    for group in ABLATIONS:
        part=frame[frame.group==group];deltas=[]
        for seed in [42,43,44]:
            a=frame[(frame.group=='A')&(frame.seed==seed)].iloc[0]
            b=part[part.seed==seed].iloc[0];deltas.append(100*(b.macro_f1-a.macro_f1))
        aggregate.append(dict(group=group,name=NAMES[group],best_epochs=part.best_epoch.tolist(),
                              **{key+suffix:float(part[key].mean() if suffix=='_mean' else part[key].std(ddof=1))
                                 for key in ['accuracy','precision','recall','f1','macro_f1','loss','final_macro_f1']
                                 for suffix in ['_mean','_std']},
                              delta_vs_A_pp=float(np.mean(deltas)),paired_deltas_pp=deltas))
    pd.DataFrame(aggregate).to_csv(LOCAL/'comparison.csv',index=False,encoding='utf-8-sig')
    save(LOCAL/'summary.json',dict(groups=aggregate,depth_selection=selection['aggregate'],
                                   selected_depth=selection['selected_depth'],verified_runs=len(records),
                                   test_evaluated=False,standard_translation_reproduced=False))
    save(LOCAL/'artifact_manifest.json',dict(runs=manifest,local_evidence='run_records',
                                            checkpoint_root=str(LARGE)))
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for ax,group in zip(axes.flat,['E','F','G','H']):
        for selected,color in [('A','#2369A8'),(group,'#D87516')]:
            for seed in [42,43,44]:
                h=histories[selected,seed]
                ax.plot([r['epoch'] for r in h],[r['val_macro_f1'] for r in h],color=color,alpha=0.55,label=f'{selected}/{seed}')
        ax.set(title=f'A vs {group}',xlabel='Epoch',ylabel='Validation Macro-F1');ax.legend(fontsize=7,ncol=2)
    fig.tight_layout();fig.savefig(LOCAL/'ablation_curves.png',dpi=170);plt.close(fig)
    write_report(aggregate,selection,manifest)
    print(pd.DataFrame(aggregate)[['group','accuracy_mean','macro_f1_mean','macro_f1_std','delta_vs_A_pp']].to_string(index=False))


def write_report(aggregate,selection,manifest):
    lines=['# 校准初始化的标准编码器基线','',
           '本轮采用原Transformer编码器的核心结构作为参考，在外卖情感分类上作任务适配。没有论文或同学在本任务上的明确数值参照，因此不是WMT翻译分数复现，也不声称复现了同学的结果。',
           '参考：Vaswani et al. Attention Is All You Need. https://arxiv.org/html/1706.03762v7','',
           '## 与此前重构不同的设置','',
           '1. 词嵌入以标准差1/sqrt(d_model)初始化，再乘sqrt(d_model)，初始输入RMS约1，正弦位置RMS约0.707。避免在这一版继续使用0.02嵌入和0.1位置缩放。',
           '2. 前馈激活采用ReLU，128维、FFN512、4头、Post-LN，使用可学习CLS分类。原论文使用512维、FFN2048、8头和翻译解码器，本任务按较小规模适配。',
           '3. Adam beta=(0.9,0.98)、eps=1e-9，150步warmup后反平方根衰减，峰值学习率0.0005，Dropout0.1、标签平滑0.1。固定最多30轮和5轮早停，普通验证CE用于同分选择。',
           '4. 只注册2层和6层两套完整模型，各跑种子42、43、44，以完整模型三种子平均Macro-F1选深度，消融排序不参与选择。',
           '所有文本标签、数据划分和训练词表规则沿用原自然数据。未使用外部预训练、合成增强或高层Transformer接口。',
           '', '## 完整基线深度选择','', '| 层数 | 验证Macro-F1均值±样本标准差 | 普通验证CE均值 |','|---:|---:|---:|']
    for row in selection['aggregate']:lines.append(f"| {row['depth']} | {row['macro_f1_mean']:.2%} ± {row['macro_f1_std']:.2%} | {row['loss_mean']:.4f} |")
    lines+=['',f"选定{selection['selected_depth']}层，再按同一公共配方重训八组。",'',
            '## 八组消融与训练策略对照','',
            '| 组别 | 配置 | Accuracy | Precision | Recall | F1 | Macro-F1±样本标准差 | 相对A百分点 |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in aggregate:lines.append(f"| {r['group']} | {r['name']} | "+' | '.join(f"{r[k+'_mean']:.2%}" for k in ['accuracy','precision','recall','f1'])+
        f" | {r['macro_f1_mean']:.2%} ± {r['macro_f1_std']:.2%} | {r['delta_vs_A_pp']:+.2f} |")
    lines+=['','Precision、Recall、F1以1为正类。B比较AdamW与衰减0.01这个优化配方，不能归因于单独改变优化器；与前版B/D配置不同。D在本轮改为关闭标签平滑，不能与旧版关闭衰减组混称。',
            '', '| 组别 | 最佳轮次 42/43/44 | 相对A逐种子Macro-F1差值 百分点 |','|---|---|---|']
    for r in aggregate:lines.append(f"| {r['group']} | "+'/'.join(map(str,r['best_epochs']))+' | '+'、'.join(f'{v:+.2f}' for v in r['paired_deltas_pp'])+' |')
    lines+=['','## 解释与限制','',
            '消融数值用于检验组件在当前设置的作用，不预设全模型第一。均值方向与逐种子一致性要同时看，未作统计显著性检验。',
            '原验证集在开发中已多次使用，结果存在选择偏差。本轮不在原测试上挑模型或重评估，旧版88.73%独立测试分数不属于此模型。',
            '同一深度的各组公共参数初始值相同；关闭归一化不改变其他权重的随机初值。不同深度的完整模型并非同一参数集合，深度选择只是配方选择。',
            '一项消融组更好不能通过换种子、改标签或缩减其训练预算“修正”。若同学有另一排序，需要比较其结构、划分及指标口径。',
            '', '## 训练曲线','', '![真实早停轨迹](ablation_curves.png)','',
            '已逐一重放27份最佳权重，并复核预测、普通验证CE、数据指纹、配置、完整日志、最佳轮次和同种子公共初始化。',
            '项目内run_records保存全部配置、日志和预测；完整权重保存在D:/CodexTaskCache/lab3-standard-20261217，artifact_manifest.json记录SHA-256。']
    (LOCAL/'标准基线结果.md').write_text('\n'.join(lines),encoding='utf-8')
    selected=LOCAL/'selected';selected.mkdir(exist_ok=True)
    result=next(r for r in selection['results'] if r['config']['layers']==selection['selected_depth'] and r['config']['seed']==42)
    for name in ['best.pt','metrics.json','config.json','history.json','predictions.npz']:shutil.copy2(Path(result['folder'])/name,selected/name)
    shutil.copy2(LOCAL/'vocab.json',selected/'vocab.json')


if __name__=='__main__':main()
