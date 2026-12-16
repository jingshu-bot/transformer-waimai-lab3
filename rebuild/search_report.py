"""Audit saved research runs, ranking, paired ablations and confidence limits."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from search import OUTPUT,LOCAL,data,evaluate
from search_model import ResearchClassifier
from train import seed_all,save


def main():
    protocol=json.loads((LOCAL/'protocol.json').read_text(encoding='utf-8'))
    for name,digest in protocol['old_test_hashes'].items():
        import hashlib
        from data import ROOT
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    screen=json.loads((LOCAL/'screen.json').read_text(encoding='utf-8'))
    confirmation=json.loads((LOCAL/'confirmation.json').read_text(encoding='utf-8'))
    ablations=json.loads((LOCAL/'ablation.json').read_text(encoding='utf-8'))
    seen={r['folder']:r for r in screen+confirmation['results']+ablations}
    torch.set_num_threads(4);seed_all(42)
    cache={}
    for folder,r in seen.items():
        source=Path(folder);cfg=r['config'];frequency=cfg['min_freq']
        if frequency not in cache:
            arrays,vocab,fingerprint,ids=data(frequency)
            cache[frequency]=(torch.from_numpy(arrays['val'][0]).cuda(),torch.from_numpy(arrays['val'][1]).cuda(),len(vocab),fingerprint,ids)
        x,y,vocab_size,fingerprint,ids=cache[frequency]
        assert fingerprint==r['fingerprint'] and not r['test_evaluated']
        history=json.loads((source/'history.json').read_text(encoding='utf-8'))
        assert len(history)==r['epochs']
        assert [h['epoch'] for h in history]==list(range(1,len(history)+1))
        assert max(history,key=lambda h:(h['val_macro_f1'],-h['val_loss']))['epoch']==r['best_epoch']
        ckpt=torch.load(source/'best.pt',map_location='cuda',weights_only=True)
        assert ckpt['config']==cfg and ckpt['epoch']==r['best_epoch']
        m=ResearchClassifier(vocab_size,cfg).cuda();m.load_state_dict(ckpt['state'])
        replay,logits=evaluate(m,x,y)
        assert abs(replay['loss']-r['validation']['loss'])<1e-6
        assert abs(replay['macro_f1']-r['validation']['macro_f1'])<1e-12
        with np.load(source/'predictions.npz') as p:
            np.testing.assert_array_equal(p['y_true'],y.cpu().numpy())
            np.testing.assert_array_equal(p['row_ids'],ids)
            np.testing.assert_allclose(p['logits'],logits,atol=1e-6,rtol=1e-5)
        print('VERIFIED',folder,flush=True)
    screen_table=pd.DataFrame([dict(candidate=r['candidate'],**{k:r['validation'][k] for k in ['accuracy','precision','recall','f1','macro_f1','loss']},
                                    best_epoch=r['best_epoch'],epochs=r['epochs']) for r in screen])
    screen_table.to_csv(LOCAL/'screen.csv',index=False,encoding='utf-8-sig')
    rows=[];aggregate=[]
    for r in ablations:
        rows.append(dict(group=r['group'],seed=r['config']['seed'],**{k:r['validation'][k] for k in ['accuracy','precision','recall','f1','macro_f1','loss']},
                         best_epoch=r['best_epoch'],epochs=r['epochs'],folder=r['folder']))
    frame=pd.DataFrame(rows);frame.to_csv(LOCAL/'ablation_per_seed.csv',index=False,encoding='utf-8-sig')
    for group in 'ABCDEFGH':
        part=frame[frame.group==group];diff=[]
        for seed in [42,43,44]:
            a=frame[(frame.group=='A')&(frame.seed==seed)].iloc[0]
            b=part[part.seed==seed].iloc[0];diff.append(100*(b.macro_f1-a.macro_f1))
            ar=next(r for r in ablations if r['group']=='A' and r['config']['seed']==seed)
            br=next(r for r in ablations if r['group']==group and r['config']['seed']==seed)
            assert ar['initial_hash']==br['initial_hash']
        aggregate.append(dict(group=group,**{k+suffix:float(part[k].mean() if suffix=='_mean' else part[k].std(ddof=1))
                                             for k in ['accuracy','precision','recall','f1','macro_f1','loss'] for suffix in ['_mean','_std']},
                              delta_vs_A_pp=float(np.mean(diff)),paired_deltas_pp=diff))
    table=pd.DataFrame(aggregate);table.to_csv(LOCAL/'ablation_comparison.csv',index=False,encoding='utf-8-sig')
    save(LOCAL/'summary.json',dict(selected=confirmation['selected'],confirmation=confirmation['aggregate'],
                                  ablation=aggregate,verified_runs=len(seen),new_test_evaluated=False))
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    axes[0].bar(screen_table.candidate,100*screen_table.macro_f1,color='#497DA3');axes[0].set(ylim=(0,100),ylabel='Screen validation Macro-F1 (%)');axes[0].tick_params(axis='x',rotation=45)
    axes[1].bar(table.group,100*table.macro_f1_mean,yerr=100*table.macro_f1_std,capsize=3,color='#D87516');axes[1].set(ylim=(0,100),ylabel='Three-seed validation Macro-F1 (%)')
    fig.tight_layout();fig.savefig(LOCAL/'comparison.png',dpi=170);plt.close(fig)
    lines=['# 第二轮完整模型配方搜索与消融','',
           '在上次CLS重构版基础上，先固定12个完整模型配方，仅用种子42和原自然验证集筛选前两名；再用种子43、44确认，最后按三种子平均完整模型Macro-F1选配方。消融不参与配方筛选。',
           '候选覆盖pre/post归一化、CLS/均值/均值最大值聚合、固定/可学习位置、少量正则化/学习率/词频参数。所有Q/K/V、多头拆分拼接、位置生成与遮罩仍为手写基础层。',
           '这些并非同一因素的单项对照，而是完整配方筛选。最终消融才固定配方仅改一个因素。',
           '数据标签不改，沿用固定训练/验证划分；未读取测试样本或执行测试推理，旧测试文件哈希不变。所有模型从随机初始化开始，不使用预训练权重。',
           '验证集已多次用于开发，有选择偏差。分数提升不自动等同于独立泛化提升，不能把某次最好分作为保证。','',
           '## 筛选结果（单种子，仅作筛选）','',screen_table[['candidate','accuracy','macro_f1','best_epoch']].to_markdown(index=False),
           '','## 三种子确认','',pd.DataFrame(confirmation['aggregate']).to_markdown(index=False),
           '',f"选择配方：{confirmation['selected']}。",'',
           '## 八组最终对照','',
           '| 组别 | Accuracy均值 | Macro-F1均值 ± 样本标准差 | 相对A百分点 | 逐种子差值 |',
           '|---|---:|---:|---:|---|']
    for r in aggregate:lines.append(f"| {r['group']} | {r['accuracy_mean']:.2%} | {r['macro_f1_mean']:.2%} ± {r['macro_f1_std']:.2%} | {r['delta_vs_A_pp']:+.2f} | "+'、'.join(f'{x:+.2f}' for x in r['paired_deltas_pp'])+' |')
    lines+=['','A完整、B Adam、C无Dropout、D无权重衰减、E无位置编码、F单头、G无残差、H无归一化。各组共享同种子的公共参数初值和每轮训练顺序，最大25轮，连续4轮无验证改善早停。实际训练轮数因早停而不同。',
            '未预设消融排序，没有删除不利种子或改变评估口径。未做统计显著性检验，不能把小差异认定为模块普遍有效或无效。',
            '可学习位置、均值/最大值拼接等若被选中，属于新的架构选择；不应与旧单头实现混为一谈。',
            '','![验证配方与消融](comparison.png)','',
            'C盘容量不足，完整权重、逐轮日志、配置和预测位于D:/CodexTaskCache/lab3-search-20261217。项目中保留协议、筛选列表、指标、汇总及所选完整模型副本。']
    (LOCAL/'配方搜索结果.md').write_text('\n'.join(lines),encoding='utf-8')
    import shutil
    destination=LOCAL/'selected';destination.mkdir(exist_ok=True)
    selected_run=next(r for r in ablations if r['group']=='A' and r['config']['seed']==42)
    for n in ['best.pt','config.json','vocab.json','history.json','metrics.json','predictions.npz']:
        shutil.copy2(Path(selected_run['folder'])/n,destination/n)
    print(table[['group','accuracy_mean','macro_f1_mean','macro_f1_std','delta_vs_A_pp']].to_string(index=False))


if __name__=='__main__':main()
