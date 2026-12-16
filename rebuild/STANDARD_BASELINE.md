# 标准编码器基线适配

本轮不需要同学代码才能实施：根据《Attention Is All You Need》的编码器结构，固定核心组件与训练规则，
在waimai评论分类上适配，比较两层和六层的完整模型，然后重训消融。
这是原理与结构参照，不是机器翻译论文的数值复现，也不是已知同学设置的复现。

## 实现

`standard_baseline.py` 单独实现ReLU前馈、Post-LN残差块与CLS分类器，
注意力使用 `rebuild/model.py` 中手写Q/K/V和多头拆分计算，没有调用框架高层注意力。

本轮词嵌入标准差为1/sqrt(width)，乘sqrt(width)后初始RMS约为1；
正弦位置编码系数为1，RMS约0.707，不继续使用早期很小的词嵌入和位置缩放组合。
这是当前配方的尺度选择，并非原论文强制规定的唯一初始化。

Adam使用beta=(0.9,0.98)、eps=1e-9，150步warmup后反平方根衰减。
峰值学习率0.0005是本任务适配值，不照搬论文4000步warmup的绝对时长。
128维、FFN512、4头；原论文使用512维、FFN2048、8头，本任务没有翻译解码器。

## 配方选择

只比较2层和6层的完整模型，每套使用42、43、44三个种子。
按三种子平均自然验证Macro-F1最高选深度，同分取较低普通验证CE。
只在选定深度后运行八组对照，不依据消融是否全下降来选基线。

全部使用同一自然训练/验证划分、训练词表、batch128、最大30轮、5轮早停。
早停会令实际训练长度不同；不能将其误报为各组完整训练30轮。
验证损失不带标签平滑，分类阈值不另行调优。

## 组别

A完整；B比较AdamW＋衰减0.01的优化配方；C关闭全部Dropout；D关闭标签平滑；
E去位置编码；F单头但总宽度与参数量保持；G同时去除每层两处残差；H同时去除每层两处LayerNorm。

B不应归因于单独一个优化器差异；D与旧实验的“关闭衰减”不同，结果需按本轮定义报告。

## 复现

从项目根目录运行：

```powershell
.\.venv\Scripts\python.exe rebuild/verify_standard.py
.\.venv\Scripts\python.exe -u rebuild/run_standard.py
.\.venv\Scripts\python.exe rebuild/summarize_standard.py
.\.venv\Scripts\python.exe -u rebuild/deep_standard_check.py
.\.venv\Scripts\python.exe rebuild/report_deep_standard.py
```

C盘空间不足，本轮大权重写入 `D:/CodexTaskCache/lab3-standard-20261217`。
换电脑运行可修改 `run_standard.py` 的LARGE变量。
项目内 `rebuild/standard_results` 保存协议、数据指纹、指标、逐轮日志、逐样本预测和一个所选完整基线副本。

结果见 [标准基线结果](standard_results/标准基线结果.md)。

## 本轮实际结果

共完成39次新训练：2/6层完整模型各三个种子（6次），选中2层后的其余七组各三个种子（21次），
以及6层E/F/G/H各三个种子的探索性深度复验（12次）。完整训练按30轮上限与5轮早停运行。

2层完整模型验证Accuracy为89.50%、Macro-F1为87.93%；6层完整模型Macro-F1为87.91%。
2层关闭Dropout的Macro-F1下降0.95个百分点，三个种子均下降。
无LayerNorm在2层反而提高0.77个百分点，在6层下降33.90个百分点至54.01%，并伴随明显增大的裁剪前梯度。
位置编码、多头和残差没有显示出统一、稳定的分类收益；这轮没有达到所有消融均下降的预期。

详见 [深层机制复验](standard_results/深层机制复验.md) 和 [逐种子深度对照](standard_results/depth_per_seed.csv)。
两层深度选择在补做深层消融前已确定，不能用六层归一化的降幅事后宣称六层完整模型性能更好。
本轮39份不同权重已重放核对，日志、预测和配置已归档；
`standard_results/complete_artifact_manifest.json` 记录全部完整权重的SHA-256与D盘位置。

## 如何解释

目标是实现正确、训练公平、结果可核对的完整基线。性能和所有消融方向都由实际数据决定。
无位置或单头不降分时保留该发现，不能通过不等训练预算、重标标签、改划分或挑种子制造预期排序。
同样不能将“消融降分更多”的版本自动当作性能更强的版本。

本任务的词序扰动诊断已显示大多数短评论预测对词序不敏感；
其原数据分布与噪声可能限制强组件优势。未经独立人工标注与新数据评估，不能给出所谓准确率上限。
旧测试集已经使用，本版不重新用它选择配方；全部新分数均为开发验证结果。

参考：[Attention Is All You Need](https://arxiv.org/html/1706.03762v7)。
