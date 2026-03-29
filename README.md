# 基于 Transformer 的字符级多位数加法

 《基于 Transformer 的字符级多位数加法实验》的参考实现：Decoder-only 小型 Transformer 在字符级语言建模任务上学习 `a+b=结果` 格式，并完成训练曲线与自回归测试。

## 项目结构

| 文件 | 说明 |
|------|------|
| `data.py` | 字符表（`0–9`、`+`、`=`、空格 padding）、`make_dataset()` 生成训练/验证序列 |
| `model.py` | `TinyTransformerLM`：Embedding、正弦位置编码、多层因果自注意力 + FFN + 残差与 LayerNorm、输出 `Linear` |
| `train.py` | 训练循环、记录 train/val loss、绘制 `loss_curve.png`、测试 `123+456=`、保存检查点 |
| `main.py` | 主入口：`train` 子命令训练，`test` 子命令仅加载 `.pt` 做推理 |
| `requirements.txt` | Python 依赖 |

训练完成后会生成（若已训练过则目录中可能已有）：

- `loss_curve.png`：训练/验证 loss 曲线  
- `tiny_transformer_lm.pt`：模型权重与 `arch` 等元数据  

## 环境

Python 3.10+ 建议。安装依赖：

```bash
pip install -r requirements.txt
```

## 运行

在项目目录 `transformer_addition` 下执行。

### 推荐：`main.py` 两种模式

说明：文档里的 `[]` 只表示「可选」，**不要**把方括号本身输入终端。

```bash
# 从头训练或重新训练（与 train.py 行为一致，会覆盖保存 tiny_transformer_lm.pt）
python main.py train --quick
python main.py train --small --epochs 50

# 仅加载已有权重，测试任意前缀（可多次 -p；默认检查点为本目录 tiny_transformer_lm.pt）
python main.py test -p "789+987=" -p "12+34="
python main.py test -c tiny_transformer_lm.pt -p "789+987="
```

不写 `-p` 时，`test` 默认只测 `123+456=`。

### 也可直接调用 `train.py`

```bash
python train.py [--quick] [--small] [--epochs N]
```

### 训练相关参数

| 参数 | 说明 |
|------|------|
| `--quick` | 小数据量、默认 8 个 epoch，用于快速冒烟 |
| `--small` | 更小模型（`d_model=128`，4 层），CPU 上更快 |
| `--epochs N` | 覆盖默认训练轮数（默认 60） |

示例：

```bash
python main.py train --small --epochs 50
python main.py train --quick
python main.py test -c tiny_transformer_lm.pt -p "789+987="
```

## 数据与模型

- 训练集 **20 000** 条、验证集 **2 000** 条（`--quick` 时除外）  
- 最大序列长度 **16**  
- 加法样本在 `0..9999` 范围内随机生成，格式 `a+b=结果`  

## 自回归测试

默认在训练结束后对前缀 `123+456=` 进行贪心解码；答案位数由算式中 `a+b` 的和的数字位数确定（本例为 3 位，期望输出 `579`）。

## 结果展示

以下为一次典型训练与测试的截图（具体数值随随机种子、硬件与训练轮数可能变化）。

### Loss 曲线

训练集与验证集 loss 随 epoch 变化（`loss_curve.png`）：

![训练与验证 loss 曲线](loss_curve.png)

### 模型输出示例

使用 `python main.py test`（默认测试 `123+456=`）的终端输出截图（`output_demo.png`）：

![模型测试输出示例](output_demo.png)

### 分析
字符级加法这个任务对 LM 来说难，且当前训练程度/数据覆盖不足以支撑稳定算术，贪心解码放大了错误，因此造成与预期值偏差较大。
