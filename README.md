# AWGAN 残基图数据增强与预测

本项目以 `AWGAN2.1.py` 为数据增强入口，将蛋白质残基特征构造成图，对少数类节点进行增强，再使用图神经网络训练和预测。本文对应仓库中的四个脚本，不包含其他历史版本或 Web 服务。

## 文件说明

| 文件 | 功能 |
| --- | --- |
| `extract_seq_feat2.py` | 提取并拼接 ESM2 和 ProtT5 的逐残基特征，保存为 `.npz` |
| `feat.aling0.7_3.py` | 使用混合距离构建 KNN 残基图，默认 `k=3` |
| `AWGAN2.1.py` | 训练少数类概率预测器、过滤噪声、训练 AWGAN 并生成增强图 |
| `predict1.py` | 训练图模型、在验证集上选择阈值，并在独立测试集上评估和导出预测 |
| `Raw_data/` | 原始蛋白质序列及逐残基标签 |
| `requirements.txt` | 上述四个脚本的第三方依赖 |
| `.gitignore` | 忽略本地缓存、模型权重和生成结果 |

运行顺序：原始序列 → 特征提取 → 构图 → 训练集 AWGAN 增强 → 图模型训练与测试。测试集只进行特征提取和构图。

## 环境与安装

在独立的 Python 环境中安装依赖：

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` 根据脚本实际导入列出依赖，尚未锁定经过完整训练验证的版本。复现实验时应记录 Python、各依赖、PyTorch 与 CUDA 的实际版本。

- 特征提取脚本要求 CUDA 可用；请为运行机器安装适配的 CUDA 版 PyTorch。
- `AWGAN2.1.py` 自动选择可用的 CUDA，否则使用 CPU。
- `predict1.py` 默认使用 CPU，可通过环境变量 `PREDICT_DEVICE` 选择 `cuda` 或 `auto`。
- 特征提取首次运行需要下载 `esm2_t36_3B_UR50D` 和 `Rostlab/prot_t5_xl_uniref50`。预留模型缓存、特征文件所需的磁盘空间及运行内存、显存。
- 本流程使用 PyTorch 实现图计算，不需要额外安装 `torch-geometric`。

检查 CUDA：

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

## 数据格式

特征提取支持每条记录 **3 行或 4 行**，按以 `>` 开头的记录头识别边界，也支持同一文件中混合这两种记录。忽略空行，序列转为大写；每条序列应写在一行中。

三行示例：

```text
>example_A
ACDEFG
001010
```

四行示例：

```text
>example_A
ACDEFG
001010
000010
```

特征提取只读取编号和序列，不使用标签，也不在这一步判断两行标签各自的含义。每条记录必须包含编号、序列及 1 或 2 行标签；空文件、缺少记录头或记录行数错误会报错。

**下游标签格式不同：** `AWGAN2.1.py` 和 `predict1.py` 的标签读取器仍要求三行格式，即编号、序列、单行二分类标签。标签长度应等于序列长度，编号应与对应图文件一致。如果原始数据是四行，需要根据实验定义选择其中一行标签，另存为三行标签文件；特征提取仍可直接使用原四行文件。

例如，`PDNA-543-train.txt` 和 `PDNA-224-test.txt` 为三行记录，可直接用于下述流程。上传数据时，请同时说明数据来源、划分及标签含义。

## 运行示例

以下以 `PDNA-543-train.txt` 为训练集、`PDNA-224-test.txt` 为测试集，使用 ESM2 + ProtT5 拼接特征示范。所有命令均在项目根目录执行。目录名称用于区分实验配置，不代表模型会自动切换特征类型。

脚本中仍有本机绝对路径。请按下面的配置和参数指定路径，再运行；直接依次运行四个脚本的默认配置不能保证目录衔接。

### 1. 提取训练集和测试集特征

在 `extract_seq_feat2.py` 顶部的 `CONFIG` 中设置：

```python
"input_file": "Raw_data/PDNA-543-train.txt",
"output_dir": "data/feature/seq543_concat_esm2_prott5",
```

运行：

```bash
python extract_seq_feat2.py
```

然后将同一配置中的这两个值改为：

```python
"input_file": "Raw_data/PDNA-224-test.txt",
"output_dir": "data/feature/seq224_concat_esm2_prott5",
```

再次执行 `python extract_seq_feat2.py`。训练集与测试集必须使用相同的模型、表示层及特征拼接方式。脚本目前通过 `CONFIG` 配置输入输出，没有对应的命令行选项。

### 2. 分别构建训练图和测试图

```bash
python feat.aling0.7_3.py --feature-dir data/feature/seq543_concat_esm2_prott5 --output-dir data/graph/seq543_concat_knn3_mix07 --k 3
python feat.aling0.7_3.py --feature-dir data/feature/seq224_concat_esm2_prott5 --output-dir data/graph/seq224_concat_knn3_mix07 --k 3
```

该脚本使用 `0.7 × 余弦距离 + 0.3 × 欧氏距离` 选择邻居，建立双向边，原始边权为 1；当前代码没有添加序列相邻边。文件名中的 `0.7` 是混合距离系数，不是相似度筛选阈值。

### 3. 使用 AWGAN2.1 增强训练图

```bash
python AWGAN2.1.py --graph-dir data/graph/seq543_concat_knn3_mix07 --label-file Raw_data/PDNA-543-train.txt --output-dir data/graph_aug/seq543_concat_awgan21_knn3_ratio1_1 --target-majority-per-minority 1 --k 3 --seed 42
```

显式指定路径会覆盖 `AWGAN2.1.py` 中的本机默认路径。增强步骤先训练少数类概率预测器，再结合 Local Outlier Factor 和 One-Class SVM 过滤少数类噪声，并训练生成器。生成节点与原节点之间按混合距离连接，新增边权使用分类器给出的少数类概率。

主要参数及代码默认值：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--graph-dir` | 代码中的 `DEFAULT_GRAPH_DIR` | 输入训练图目录 |
| `--label-file` | 代码中的 `DEFAULT_LABEL_FILE` | 三行格式的训练标签文件 |
| `--output-dir` | 代码中的 `DEFAULT_OUTPUT_DIR` | 增强图输出目录 |
| `--minority-label` | `1` | 少数类标签 |
| `--majority-label` | `0` | 多数类标签 |
| `--target-majority-per-minority` | `1` | 目标多数类 / 少数类比例；设为 1 表示目标 1:1 |
| `--k` | `3` | 每个生成节点连接的原节点数量，受原节点总数限制 |
| `--latent-dim` | `16` | 生成器噪声维度 |
| `--gan-epochs` | `100` | AWGAN 训练轮数 |
| `--classifier-epochs` | `50` | 少数类概率预测器的训练轮数上限，可提前停止 |
| `--batch-size` | `256` | 训练和生成使用的批大小 |
| `--seed` | `42` | 随机种子 |

比例按每张图单独计算；程序只增加少数类节点，已达到目标的图不会删除节点，因此不保证所有图都恰好达到该比例。类别参数应与数据的实际二分类标签保持一致，比例参数应为正整数。

可查看完整参数：

```bash
python AWGAN2.1.py --help
```

### 4. 训练并评估图模型

在 `predict1.py` 顶部设置：

```python
TRAIN_GRAPH_DIR = "data/graph_aug/seq543_concat_awgan21_knn3_ratio1_1"
TEST_GRAPH_DIR = "data/graph/seq224_concat_knn3_mix07"
TEST_LABEL_FILE = "Raw_data/PDNA-224-test.txt"
OUTPUT_DIR = "data/predict"
```

保留其后根据 `OUTPUT_DIR` 构造输出文件路径的代码，然后运行：

```bash
python predict1.py
```

如需在 PowerShell 中指定 GPU：

```powershell
$env:PREDICT_DEVICE = "cuda"
python predict1.py
```

该脚本包含训练过程，并不是只加载现成权重的推理入口。它按蛋白质划分训练集和验证集，使用默认种子 `42、43、44` 分别训练，通过验证集 MCC 选择模型及阈值，再评估独立测试集。日志中部分数据集名称为固定文本，请以实际配置路径为准。

本流程按当前实现先增强训练数据，再由预测脚本划分训练与验证蛋白质；如需严格独立的验证评估，应在数据增强之前完成划分，仅使用训练部分拟合增强器。

## 输出文件

- 特征 `.npz`：包含 `pdb_id`、`chain`、`seq`、`seq_feat`。
- 原始图 `.npz`：包含残基特征、`edge_index`、`edge_weight` 等字段。
- 增强图 `.npz`：额外包含 `y`、`generated_mask`、`new_node_minority_prob` 等字段。生成的是特征节点，不是新生成的氨基酸序列；`seq` 仍对应原始残基。
- 预测目录：输出各随机种子的模型、全局最佳模型、种子运行记录和逐残基预测 CSV。保留的文件名中可能包含 `copy` 或 `seq129`，这些名称不改变实际输入数据。

## 上传 GitHub

建议上传四个主脚本、`tests/`、本 README、`requirements.txt`、`.gitignore`，以及允许分发的 `Raw_data/` 数据或其获取说明。实验结论如依赖特定模型或预计算特征，应另附下载方式和配置说明。

`.gitignore` 默认忽略 `data/` 中的生成文件、模型权重、缓存和日志，保留 `Raw_data/*.txt`。它不会自动取消已被 Git 跟踪的文件，也不会在 GitHub 网页手工上传时筛选文件。

## 解析器检查

安装依赖后可运行：

```bash
python -m unittest discover -s tests -v
```

这些检查覆盖三行、四行、混合记录、空行与 BOM、错误记录，以及原 `parse_four_line_format` 函数入口的兼容性；不下载模型或启动训练。
