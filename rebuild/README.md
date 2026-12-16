# 实验三重构版

本目录为独立重写的模型与训练代码，原版保留，不覆盖原实验。
运行环境沿用项目的 Python 3.12 / PyTorch 2.7.1 CUDA 环境。

本目录的重构尚未超过原A/M，不作为当前主实验方案。当前采用版本与严格同种子比较见
[主方案与退步复盘](../当前采用方案.md)。

最新一轮是[标准编码器结构适配](STANDARD_BASELINE.md)：校准嵌入/位置尺度、ReLU前馈和反平方根学习率，
39次新增训练已完成。结果见[标准基线八组结果](standard_results/标准基线结果.md)与
[两层/六层机制复验](standard_results/深层机制复验.md)。下文为此前四层CLS版本及45次搜索的历史记录。

```powershell
.\.venv\Scripts\python.exe rebuild/verify.py
.\.venv\Scripts\python.exe -u rebuild/train.py
.\.venv\Scripts\python.exe rebuild/summarize.py
```

从项目根目录运行，输出为 `rebuild/results`。首次完成的训练可复用；配置不一致会报错，不覆盖已有完整结果。

- `model.py`：显式Q/K/V、缩放点积注意力、多头拆分拼接、正弦位置编码、残差、后置LayerNorm、前馈网络与CLS分类头。
- `data.py`：只读取固定训练和验证评论，验证行号/文本不交叉，仅训练集建立词表。
- `train.py`：八组配方、三个种子、warmup与余弦调度、早停、最佳权重、普通验证CE及裁剪前梯度。
- `verify.py`：独立逐头参考计算、PAD不变性、无位置模型排列不变性、消融开关、梯度和初始化检查。
- `summarize.py`：重放全部权重并核对预测、数据指纹、最佳轮次，绘制实际停止轮次的曲线。

使用4层以检查残差和归一化在更深网络中的作用，CLS聚合替代原均值聚合。
这些是新的模型设计选择，不能预先认定一定优于原版或一定让所有消融降分。
验证集被多轮开发使用，结果属于开发集对照；原测试已使用，不在本版重新测试选模。

结果入口：[重构版实验结果](results/重构实验结果.md)。

## 当前运行结果

八组三种子共24次运行已完成，全部最佳权重和保存预测均经重放复核。
完整模型验证Accuracy均值89.89%，Macro-F1均值88.42%，样本标准差0.11个百分点。
相对完整模型，关闭Dropout平均下降0.31、去残差下降0.10、去LayerNorm下降0.36个百分点。
无位置编码下降约0.04个百分点，差异很小；单头均值反而提高0.27个百分点，但标准差约0.75个百分点，不能宣称多头稳定胜出。

本版体现的是新模型与可审查的实验流程，不是已经获得更高性能的成果。
与原版不同的模型和训练设置同时发生在版本之间，因此版本间差异不能归因于单个修改。
正式使用哪版应依据完整对照证据判断，不能仅挑消融排序更符合预期的那一版。

## 继续搜索的结果

第二轮新增45次训练，比较12个完整配方、三种子确认、八组消融，以及一致性正则化和EMA。
详见 [本轮重构总结果](search_results/本轮重构总结果.md)。
本轮仍未超过此前M模型的三种子平均验证Macro-F1，也没有得到全部组件稳定降分的消融结果。
原数据标签、自然训练/验证划分与旧独立测试结果不变。

```powershell
.\.venv\Scripts\python.exe rebuild/verify_search.py
.\.venv\Scripts\python.exe -u rebuild/search.py screen
.\.venv\Scripts\python.exe -u rebuild/search.py confirm
.\.venv\Scripts\python.exe -u rebuild/search.py ablate
.\.venv\Scripts\python.exe rebuild/search_report.py
.\.venv\Scripts\python.exe -u rebuild/consistency_study.py screen
.\.venv\Scripts\python.exe -u rebuild/consistency_study.py confirm
.\.venv\Scripts\python.exe -u rebuild/consistency_control.py
.\.venv\Scripts\python.exe rebuild/summarize_search_round.py
.\.venv\Scripts\python.exe rebuild/archive_search_records.py
```

因C盘空间不足，训练权重写入D:/CodexTaskCache/lab3-search-20261217；换电脑运行需先修改search.py中OUTPUT。
项目内search_results/run_records保留所有45次运行的配置、词表、完整逐轮日志和验证logits，
artifact_manifest.json记录完整权重SHA-256和原位置，selected文件夹保留架构搜索所选完整模型副本。
筛选阶段只有一个种子，只有进入确认的配方才有三种子均值；不能将单次筛选分数当作稳定结果。
