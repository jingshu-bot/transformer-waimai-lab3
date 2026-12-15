# 神经网络实验三

手写 Transformer 编码器，运行外卖评论二分类的八组实验。

## 阅读入口

| 内容 | 文件 |
|---|---|
| 工作汇报 PPT | [实验三 Transformer 工作汇报](outputs/实验三_Transformer工作汇报.pptx) |
| 实验材料索引 | [开始阅读](开始阅读.md) |
| 原版独立测试 | [准确率 88.73%，Macro-F1 87.14%](results_final_test/最终泛化评估结果.md) |
| 统一标签平滑八组实验 | [三训练种子的验证对比](results_final_ls01/最终八组实验汇总.md) |
| 完整模型改进 | [位置缩放与注意力池化，五种子复验](results_improvement_study/完整模型改进结果.md) |
| 词序与深度实验 | [针对消融差异的补充证据](补充实验结论.md) |
| 语义增强实验 | [专项提升与原任务下降的取舍](results_semantic_augmentation/语义增强实验结果.md) |
| 原理图 | [改进模块原理](改进模块原理说明.md) |
| 开发过程 | [问题与处理记录](实现过程问题记录.md) |

仓库保留代码、原始数据、固定划分、全部训练日志、图表和权重。`.venv`、下载缓存、Git 历史外的临时构建文件和旧 ZIP 不上传。
各结果目录保持原相对路径，便于复现现有脚本。历史记录中的本地绝对路径仅用于追踪来源。
尚未制作正式 Word 实验报告，PPT 不虚构未经确认的个人姓名及任务分工。

2026 年 12 月 14 日新增[语义对照与训练增强实验](results_semantic_augmentation/语义增强实验结果.md)：
216 条训练改写与 144 条独立模板诊断样本，三种子各训练 20 轮。
合成诊断准确率提高，但原验证 Macro-F1 下降且种子波动较大，增强配置暂不替换现有模型。
样本为规则生成，尚无独立人工复核，不能将其称为真实评论独立测试集。

2026 年 12 月 12 日已补做词序扰动与 2/4 层组件交叉实验：
[补充实验结论](补充实验结论.md)。词序打乱使完整模型验证 Macro-F1 平均下降约 0.12 个百分点；
移除 LayerNorm 的降幅由两层约 0.24 扩大到四层约 0.79 个百分点。

当前新增的完整模型改进候选为：保留全部 Transformer 组件，将位置编码系数设为 0.1，并使用可学习注意力池化。
在相同验证划分的五个训练种子上，Macro-F1 均值由 88.18% 提高至 88.58%，四次提高、一次下降。
[完整模型改进结果与五种子确认](results_improvement_study/完整模型改进结果.md)。
改进候选仅有验证结果，下面的独立测试分数仍属于上一版原完整模型。

补充实验同样未执行测试集推理；不更改上一版独立测试结果。

独立测试已完成：锁定完整 A 组、标签平滑 0.1、训练种子 42 的第 2 轮最佳验证权重，
在 1,198 条保留测试评论上取得 Accuracy 88.73%、Macro-F1 87.14%。
[最终泛化评估结果与错误分析](results_final_test/最终泛化评估结果.md)。

最终批次统一使用标签平滑 0.1，训练种子为 42、43、44，汇总见
[标签平滑版八组实验结果](results_final_ls01/最终八组实验汇总.md)。
补充对照与局部差异见 [简单模型与分组分析](results_mean_pooling_study/简单模型与分组分析.md)。
原始实验和调参结果分别保存在各自目录中。

## 环境

当前项目使用 Python 3.12 的 `.venv`，复用现有 Anaconda 的通用科学计算库，
PyTorch 和 jieba 安装在项目虚拟环境内。未修改全局 Python 环境。

在新环境中，可安装以下依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install jieba==0.42.1 numpy pandas scikit-learn matplotlib
```

CUDA 版安装命令来自 [PyTorch 官方历史版本说明](https://pytorch.org/get-started/previous-versions/)。
精确运行版本记录在 `results/environment.json` 中。

## 执行

在本项目目录运行原始实验（不带标签平滑）：

```powershell
.\.venv\Scripts\python.exe verify_model.py
.\.venv\Scripts\python.exe prepare_data.py --csv data/waimai_10k.csv
.\.venv\Scripts\python.exe -u run_experiments.py
.\.venv\Scripts\python.exe summarize_results.py
```

单独运行一个配置或使用其他输出目录：

```powershell
.\.venv\Scripts\python.exe -u run_experiments.py --groups A --output results_another_run
```

对完整模型单独调整 Dropout，训练种子与数据划分种子相互独立：

```powershell
.\.venv\Scripts\python.exe -u run_experiments.py --groups A --dropout 0.3 --seed 42 --output results_dropout_03
```

`--dropout` 调整相应配置的 Dropout；C 组仍固定为 0，以保持关闭 Dropout 的消融含义。
`--seed` 仅改变训练随机性，复用 `data/prepared` 中原有数据划分和训练词表。
三种子 Dropout 对比完成后，可运行 `compare_dropout.py` 复核并汇总结果。

本次复验还分别比较更窄的模型和更小学习率。以下为种子 42 的命令，种子 43、44 使用各自的新目录：

```powershell
.\.venv\Scripts\python.exe -u run_experiments.py --groups A --seed 42 --d-model 64 --d-ff 128 --output results_small_model/seed_42
.\.venv\Scripts\python.exe -u run_experiments.py --groups A --seed 42 --learning-rate 0.0003 --output results_lower_lr/seed_42
.\.venv\Scripts\python.exe compare_overfitting.py
```

复验结果见 [过拟合改进方案对比](results_overfitting_comparison/过拟合改进对比.md)。
候选方案各自与原完整模型对照，不叠加改动；原始八组实验保留。

第二轮分别测试标签平滑和更强的权重衰减。下面展示训练种子 42 的四组命令；种子 43、44
分别修改 `--seed` 和输出目录。所有结果完成后运行汇总程序：

```powershell
.\.venv\Scripts\python.exe verify_training_losses.py
.\.venv\Scripts\python.exe -u run_experiments.py --groups A --seed 42 --label-smoothing 0.05 --output results_regularization_followup/ls_005/seed_42
.\.venv\Scripts\python.exe -u run_experiments.py --groups A --seed 42 --label-smoothing 0.1 --output results_regularization_followup/ls_01/seed_42
.\.venv\Scripts\python.exe -u run_experiments.py --groups A --seed 42 --weight-decay 0.05 --output results_regularization_followup/wd_005/seed_42
.\.venv\Scripts\python.exe -u run_experiments.py --groups A --seed 42 --weight-decay 0.1 --output results_regularization_followup/wd_01/seed_42
.\.venv\Scripts\python.exe compare_regularization.py
```

`--label-smoothing` 仅改变训练损失，验证损失始终为普通交叉熵。
`--weight-decay` 调整指定组的衰减系数，D 组仍为 0。
记录 `train_loss`（训练目标）与 `train_unsmoothed_loss`（同批次普通交叉熵）。
第二轮结果见 [正则化复验结果](results_regularization_comparison/正则化复验结果.md)。

最终八组实验使用以下命令：

```powershell
.\.venv\Scripts\python.exe -u run_final_experiments.py
.\.venv\Scripts\python.exe summarize_final_experiments.py
```

此批次复用第二轮 `ls_01` 目录中已完成的 A 组三个种子，并验证其配置、数据指纹和文件哈希；
继续训练 B 至 H 的三个种子，输出至 `results_final_ls01`。
从空目录复现时，先按第二轮命令完成三个种子的 A 组标签平滑 0.1 训练。
最终汇总包含二十四次运行，新增二十一次训练。
验证指标来自各自最佳轮次，表中同时报告三种子均值和样本标准差，测试集保留到最后评估。

简单模型补充对照使用相同训练设置，新增三次训练，并复用最终八组保存的预测执行分组分析：

```powershell
.\.venv\Scripts\python.exe verify_mean_pooling.py
.\.venv\Scripts\python.exe -u run_mean_pooling_study.py
.\.venv\Scripts\python.exe analyze_mean_pooling_study.py
```

I 组为词嵌入、忽略 PAD 的均值池化、线性分类层，公共嵌入和分类层与相同种子的 A 组随机初始权重相同，
没有使用训练后的参考模型权重。长度分档与否定、转折线索词规则在计算分组指标前保存。
分组使用固定的最佳验证权重，不重新选模或调阈值。分析结果包含子集样本量和各类别数量。

完整模型改进实验使用独立模型类，原 `model.py` 和上一版测试权重保持原样：

```powershell
.\.venv\Scripts\python.exe verify_improved_model.py
.\.venv\Scripts\python.exe -u run_improvement_study.py
.\.venv\Scripts\python.exe -u run_head_followup.py
```

筛选结果已经完成并保存，最高配置为 M。锁定候选后新增两个训练种子确认，再生成最终汇总：

```powershell
.\.venv\Scripts\python.exe -u confirm_improved_candidate.py
.\.venv\Scripts\python.exe summarize_improvement_study.py
```

第一轮三因素完整组合新增 21 次训练，第二轮池化与词汇分支对照新增 6 次，
候选确认新增 4 次，共 31 次；各训练 20 轮，只使用训练和验证数据。
`results_improvement_study/selected_model` 提供 M 组种子 42 的权重、词表与配置。
加载时使用 `ImprovedSentimentTransformer(checkpoint['vocab_size'], **checkpoint['config'])`，
再加载 `checkpoint['model_state']`，与原模型权重的加载类区分。

最终独立测试由下面两个程序执行和展示：

```powershell
.\.venv\Scripts\python.exe evaluate_final_test.py
.\.venv\Scripts\python.exe report_final_test.py
```

`evaluate_final_test.py` 在读取保留测试文件前锁定模型、权重和词表哈希，执行一次推理后保存 logits、
概率和预测；检测到已有 `results_final_test/metrics.json` 时直接读取缓存，不新增测试推理。
`report_final_test.py` 只读取缓存预测，独立复核指标并生成混淆矩阵与报告。
测试后未更改模型、阈值或测试标签。先前各阶段报告中的“测试集未评估”描述当时的状态，最新状态见最终测试报告。

词序与深度补充实验：

```powershell
.\.venv\Scripts\python.exe -u run_depth_study.py
.\.venv\Scripts\python.exe -u run_shuffle_study.py
.\.venv\Scripts\python.exe summarize_depth_study.py
```

`diagnostic_protocol.py` 在新实验开始前固定排列、模型配置、梯度诊断口径及旧测试文件哈希。
词序实验复用 A、E、I 的已有三种子最佳权重，每份权重评估五种相同排列，PAD 与截断后的词元集合保持一致。
深度实验只新增四层 A、G、H 的三种子训练，二层复用原日志。四层训练新增逐轮裁剪前梯度统计；
两种深度另外用同一训练批次做固定最佳检查点梯度诊断，不与历史训练梯度混比。
全部输出保存至 `results_diagnostic_study`，原有实验结果不覆盖。

语义改写实验使用如下命令，结果存在时主程序只返回缓存状态：

```powershell
.\.venv\Scripts\python.exe -u semantic_augmentation_study.py
.\.venv\Scripts\python.exe verify_semantic_study.py
```

复用原训练词表与原验证集；训练和诊断完整句式模板隔离，情感短语由训练集提取。
增强训练替换每批约 20% 样本，保持每轮 75 个更新、20 轮及批大小不变。
训练日志中的损失是混合数据的损失；自然验证指标才用于选模，合成诊断不用于挑选轮次。
冻结词表导致诊断样本约 3.66% 可见词元为 UNK，训练增强样本无 UNK；这一差异也应纳入结果解释。
协议、样本、逐句预测与训练权重保存在 `results_semantic_augmentation`，旧独立测试未重新评估。

同一目录中已完整完成且配置、数据一致的组会跳过。重跑完整实验应指定新目录。
20 轮内选择验证集 Macro-F1 最高的权重，平分时选择验证损失更低的轮次。
这些程序不会读取测试集来训练、选模或计算分类性能。

## 实验配置

| 组别 | 相对完整模型 A 的修改 |
|---|---|
| A | 完整模型：AdamW，Dropout=0.2，weight_decay=0.01 |
| B | 改用 Adam，weight_decay 仍为 0.01 |
| C | 关闭全部 Dropout |
| D | weight_decay 改为 0 |
| E | 去掉正弦位置编码 |
| F | 4 头改为 1 头，d_model 仍为 128 |
| G | 去掉每个编码器块中的两处残差连接 |
| H | 去掉编码器块中的全部 LayerNorm |

原始批次使用训练种子 42、标签平滑 0；最终批次使用训练种子 42、43、44，标签平滑 0.1。
公共设置：batch size 128，学习率 0.001，完整训练 20 轮，
序列长度 40，d_model=128，d_ff=256，编码器 2 层，梯度裁剪范数 1.0。
使用基础层手写 Q/K/V、多头拆分拼接、缩放点积注意力和正弦位置编码。
编码器为后置层归一化结构，分类使用忽略 PAD 的均值池化。
未使用框架内置 Transformer、完整多头注意力或封装的缩放点积注意力。

数据清洗后按类别分层划分为 8:1:1。删除同一文本存在不同标签的全部记录，
避免重复文本交叉及任意保留某个冲突标签。词表仅由训练集建立，
最小词频 2，最多 20,000 词（含 PAD/UNK），jieba 使用 HMM=False，不去停用词。

## 文件

- `model.py`：手写模型与消融开关。
- `prepare_data.py`：清洗、固定划分、训练词表、填充截断。
- `run_experiments.py`：八组配置、训练日志、最佳权重与验证指标。
- `verify_model.py`：注意力数学参考、PAD 屏蔽、消融和梯度检查。
- `summarize_results.py`：汇总指标、复核结果并绘制曲线。
- `compare_dropout.py`：在原数据划分上比较 Dropout=0.2 与 0.3 的三个训练种子。
- `compare_overfitting.py`：汇总三个候选方案的三训练种子对照、复核预测与绘图。
- `compare_regularization.py`：汇总标签平滑与更强权重衰减的三种子对照，重放最佳权重验证普通交叉熵。
- `verify_training_losses.py`：检查标签平滑目标、梯度及普通验证交叉熵的计算。
- `run_final_experiments.py`：校验并复用 A 组三次训练，补跑 B 至 H，组成最终标签平滑版二十四次实验。
- `summarize_final_experiments.py`：复核二十四份配置、日志、预测和最佳权重，生成最终表格与曲线。
- `mean_pooling_baseline.py`：无编码器的均值池化对照，匹配 A 组公共随机初始权重。
- `run_mean_pooling_study.py`：固定分组规则并训练三个种子的简单模型。
- `verify_mean_pooling.py`：检查公共初始化、真实模型结构、PAD 与词序不变性、梯度。
- `analyze_mean_pooling_study.py`：复核二十七份预测，分析长度、否定和转折线索子集。
- `evaluate_final_test.py`：锁定完整模型并执行保留测试集的一次评估，后续调用读取缓存。
- `report_final_test.py`：从缓存 logits 复核指标，生成混淆矩阵、类别指标和错误样例报告。
- `improved_model.py`：完整 Transformer 的位置编码缩放、可学习池化及可选词汇分支，保留全部必要组件。
- `run_improvement_study.py`：三因素完整组合的 21 次训练及预先固定的选择协议。
- `run_head_followup.py`：最大池化和词汇融合的 6 次补充训练。
- `confirm_improved_candidate.py`：锁定 M 组后，用种子 45、46 与原模型成对复验。
- `summarize_improvement_study.py`：复核 34 份权重与预测，汇总筛选与五种子确认结果并保存改进候选。
- `verify_improved_model.py`：检查初始输出匹配、PAD 安全池化、梯度和完整编码器保留情况。
- `diagnostic_protocol.py`：固定词序与深度补充实验规则、数据指纹和旧测试文件校验值。
- `run_shuffle_study.py`：A、E、I 的词序敏感性评估，检查排列不变性并保存全部扰动预测。
- `run_depth_study.py`：四层完整、无残差、无 LayerNorm 的九次训练，记录实际裁剪前梯度。
- `summarize_depth_study.py`：复核 18 份权重，汇总深度交互、训练曲线和固定检查点梯度。
- `semantic_augmentation_study.py`：生成语义句对、固定模板隔离协议、三种子增强训练及诊断。
- `verify_semantic_study.py`：复核训练来源、编码、句对指标与新增最佳权重。
- `results/实验结果汇总.md`：实际结果与图表。
- [实现过程问题记录](实现过程问题记录.md)：初始过拟合的日志证据、原因假设与待验证方案。

Precision、Recall 和 F1 默认以 label=1 为正类；同时记录宏平均指标和各类别指标。
每组保存最佳权重、全部逐轮记录、配置、验证预测及混淆矩阵。
原始八组对比使用一个训练种子，后续复验和最终八组各使用三个训练种子；所有实验共用一次数据划分，未进行统计显著性检验。
