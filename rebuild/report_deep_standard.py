"""Audit supplemental deep checks; retain opposite results and summarize interaction."""
import hashlib,json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_standard import LOCAL,LARGE,BASE,ABLATIONS,evaluate
from standard_baseline import StandardClassifier
from train import seed_all,save
from data import ROOT,tokenize


def main():
    deep=json.loads((LOCAL/'deep_check_results.json').read_text(encoding='utf-8'))
    shallow=json.loads((LOCAL/'all_results.json').read_text(encoding='utf-8'))
    protocol=json.loads((LOCAL/'protocol.json').read_text(encoding='utf-8'))
    metadata=json.loads((LOCAL/'data_manifest.json').read_text(encoding='utf-8'))
    assert len(deep)==15
    assert {(r['group'],r['config']['seed']) for r in deep}=={(g,s) for g in 'AEFGH' for s in [42,43,44]}
    manifest=[]
    for n,h in protocol['old_test_hashes'].items():assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h
    vocab=json.loads((LOCAL/'vocab.json').read_text(encoding='utf-8'))
    val=[json.loads(s) for s in (ROOT/'data/prepared/val.jsonl').read_text(encoding='utf-8').splitlines()]
    encoded=[]
    for r in val:
        ids=[vocab.get(w,1) for w in tokenize(r['review'])[:40]] or [1];encoded.append(ids+[0]*(40-len(ids)))
    seed_all(42);torch.set_num_threads(4);x=torch.tensor(encoded,device='cuda');y=torch.tensor([r['label'] for r in val],device='cuda')
    for result in deep:
        folder=Path(result['folder']);checkpoint=torch.load(folder/'best.pt',map_location='cuda',weights_only=True)
        assert result['config']=={**BASE,'layers':6,'seed':result['config']['seed'],**ABLATIONS[result['group']]}
        history=json.loads((folder/'history.json').read_text(encoding='utf-8'))
        assert checkpoint['config']==result['config'] and checkpoint['epoch']==result['best_epoch']
        assert checkpoint['fingerprint']==metadata['fingerprint']==result['fingerprint']
        assert not result['test_evaluated'] and len(history)==result['epochs']
        assert max(history,key=lambda r:(r['val_macro_f1'],-r['val_loss']))['epoch']==result['best_epoch']
        model=StandardClassifier(len(vocab),checkpoint['config']).cuda();model.load_state_dict(checkpoint['state'])
        assert result['config']['layers']==6
        score,logits=evaluate(model,x,y)
        for key in ['accuracy','precision','recall','f1','macro_f1','loss']:
            assert abs(score[key]-result['validation'][key])<1e-6
        with np.load(folder/'predictions.npz') as p:
            np.testing.assert_allclose(logits,p['logits'],atol=1e-6,rtol=1e-5)
            np.testing.assert_array_equal(p['y_true'],y.cpu().numpy())
            np.testing.assert_array_equal(p['row_ids'],metadata['val_row_ids'])
        reference=next(r for r in deep if r['group']=='A' and r['config']['seed']==result['config']['seed'])
        assert result['shared_initial_hash']==reference['shared_initial_hash']
        target=LOCAL/'run_records'/folder.relative_to(LARGE);target.mkdir(parents=True,exist_ok=True)
        for n in ['history.json','config.json','metrics.json','predictions.npz']:shutil.copy2(folder/n,target/n)
        manifest.append(dict(folder=str(folder),checkpoint_sha256=hashlib.sha256((folder/'best.pt').read_bytes()).hexdigest()))
        print('VERIFIED DEEP',result['group'],result['config']['seed'],flush=True)
    rows=[];aggregates=[]
    for depth,part in [(2,[r for r in shallow if r['group'] in 'AEFGH']),(6,deep)]:
        for r in part:
            history=json.loads((Path(r['folder'])/'history.json').read_text(encoding='utf-8'))
            rows.append(dict(depth=depth,group=r['group'],seed=r['config']['seed'],
                             accuracy=r['validation']['accuracy'],macro_f1=r['validation']['macro_f1'],
                             loss=r['validation']['loss'],best_epoch=r['best_epoch'],
                             first_epoch_preclip_gradient_mean=history[0]['preclip_gradient_mean'],
                             first_epoch_clipped_fraction=history[0]['clipped_fraction']))
        for group in 'AEFGH':
            items=[r for r in part if r['group']==group]
            deltas=[]
            for r in items:
                ref=next(a for a in part if a['group']=='A' and a['config']['seed']==r['config']['seed'])
                deltas.append(100*(r['validation']['macro_f1']-ref['validation']['macro_f1']))
            aggregates.append(dict(depth=depth,group=group,macro_f1_mean=float(np.mean([r['validation']['macro_f1'] for r in items])),
                                    macro_f1_std=float(np.std([r['validation']['macro_f1'] for r in items],ddof=1)),
                                    delta_vs_full_pp=float(np.mean(deltas)),paired_deltas_pp=deltas))
    pd.DataFrame(rows).to_csv(LOCAL/'depth_per_seed.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(aggregates).to_csv(LOCAL/'depth_comparison.csv',index=False,encoding='utf-8-sig')
    save(LOCAL/'deep_summary.json',dict(groups=aggregates,verified_deep_checkpoints=15,
                                       additional_new_training_runs=12,total_new_training_runs=39,
                                       test_evaluated=False))
    save(LOCAL/'deep_artifact_manifest.json',dict(runs=manifest,local_evidence='run_records',checkpoint_root=str(LARGE)))
    # Merge the main round and supplemental checkpoint inventory, deduplicating reused A runs.
    original=json.loads((LOCAL/'artifact_manifest.json').read_text(encoding='utf-8'))['runs']
    inventory={r['folder']:r for r in original+manifest}
    assert len(inventory)==39
    save(LOCAL/'complete_artifact_manifest.json',dict(runs=list(inventory.values()),training_runs=39,
                                                    local_evidence='run_records',checkpoint_root=str(LARGE)))
    frame=pd.DataFrame(rows)
    fig,axes=plt.subplots(1,2,figsize=(11,4.3))
    labels=['Full','No PE','1 head','No residual','No LayerNorm'];positions=np.arange(5)
    for depth,color,offset in [(2,'#2773ad',-.12),(6,'#cc752d',.12)]:
        part=[r for r in aggregates if r['depth']==depth]
        axes[0].errorbar(positions+offset,[100*r['macro_f1_mean'] for r in part],
                         yerr=[100*r['macro_f1_std'] for r in part],fmt='o-',capsize=3,color=color,label=f'{depth} layers')
        grad=frame[frame.depth==depth].groupby('group',sort=False).first_epoch_preclip_gradient_mean.mean()
        axes[1].plot(positions,grad.loc[list('AEFGH')],marker='o',color=color,label=f'{depth} layers')
    for ax in axes:
        ax.set_xticks(positions,labels,rotation=18);ax.grid(axis='y',alpha=.2);ax.legend()
    axes[0].set(ylabel='Validation Macro-F1 (%)',title='Mean and sample SD, three seeds')
    axes[1].set(ylabel='Mean gradient norm, before clipping',title='First epoch training gradients',yscale='log')
    fig.tight_layout();fig.savefig(LOCAL/'depth_diagnostic.png',dpi=180);plt.close(fig)
    names={'A':'完整模型','E':'无位置编码','F':'单头','G':'无残差','H':'无LayerNorm'}
    lines=['# 标准编码器的深度机制复验','',
           '两层标准模型按完整模型表现被选中，但部分组件移除后更好。为检验深度是否改变作用，本轮补齐六层的E/F/G/H，每组三种子，共新增12次训练。',
           '这属于观察浅层结果后进行的探索性深度诊断，不用于事后替换此前选中配方，也不把深层更好看的消融表包装成原先筛选结论。',
           '其余设置与本轮标准基线一致；数据、训练规则和公共参数初始化不变，原测试不读取。','',
           '| 深度 | 配置 | 验证Macro-F1均值±样本标准差 | 相对同深度完整模型百分点 | 逐种子变化 |',
           '|---:|---|---:|---:|---|']
    for r in aggregates:lines.append(f"| {r['depth']} | {r['group']} {names[r['group']]} | {r['macro_f1_mean']:.2%} ± {r['macro_f1_std']:.2%} | {r['delta_vs_full_pp']:+.2f} | "+'、'.join(f'{v:+.2f}' for v in r['paired_deltas_pp'])+' |')
    two_norm=next(r for r in aggregates if r['depth']==2 and r['group']=='H')
    six_norm=next(r for r in aggregates if r['depth']==6 and r['group']=='H')
    lines+=['','## 观察结果','',
            f"无LayerNorm相对完整模型的平均差值，在两层为{two_norm['delta_vs_full_pp']:+.2f}个百分点，六层为{six_norm['delta_vs_full_pp']:+.2f}个百分点。六层无LayerNorm验证Macro-F1为{six_norm['macro_f1_mean']:.2%}，三种子均明显低于完整模型。",
            '深层无LayerNorm的裁剪前梯度明显增大；训练并非简单少跑几轮，而是在相同优化与早停规则下出现优化困难。这支持归一化作用依赖深度的局部判断，但并不能证明归一化在所有优化配方下都必需。',
            '位置编码与多头的平均分类差异较小；无残差在两个深度下均未得到稳定下降。当前数据与配方仍不能支持“所有组件均明显提高分类效果”。',
            '', '![深度消融与首轮梯度](depth_diagnostic.png)',
            '', '## 解释边界','',
            '均值、标准差与逐种子方向同时保留。某项深层消融更差，可以支持当前配方下的局部作用，但不保证更高自然分类准确率，也不代表所有任务中都成立。',
            '本次标准基线合计39次新增训练，不包含此前45次搜索和前轮24次CLS重构。所有新评估均为同一开发验证集，不是新的独立泛化测试。',
            '旧测试88.73%属于旧模型；标准基线的分数不能替换它。没有改标签、挑种子或强制让消融组使用更少训练预算。',
            '已复核15份六层最佳权重、初始化、保存预测及普通验证交叉熵。新增日志与预测已归档在项目run_records，完整权重仍在D盘。complete_artifact_manifest.json列出本轮39份权重位置及SHA-256。']
    (LOCAL/'深层机制复验.md').write_text('\n'.join(lines),encoding='utf-8')
    print(pd.DataFrame(aggregates)[['depth','group','macro_f1_mean','macro_f1_std','delta_vs_full_pp']].to_string(index=False))


if __name__=='__main__':main()
