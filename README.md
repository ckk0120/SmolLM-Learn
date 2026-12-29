# Leviathan 等人的推测解码（Speculative Decoding）算法复现与评测

用 PyTorch 从零实现双 KV 缓存推测解码，验证随机采样是否保持目标分布，并测试不同硬件、模型与编译设置下的实际提速效果。

## 小组成员与分工

| 角色 | 姓名 | 学号 | 负责模块 |
| --- | --- | --- | --- |
| A | 崔可喻 | 241830176 | 模型加载与 KV 缓存、自回归基线、逐位置概率验证 |
| B | 熊雅琪 | 241850114 | 推测解码主循环、接受与拒绝、双缓存回滚、逐轮日志与测试 |
| C | 郭佳荣 | 241276030 | 分布保持推导、有理数精确枚举、真实模型分布对照 |
| D | 程心妍 | 241850152 | 多模型配对评测、统计分析、图表生成与提速条件分析 |

## 选题背景

语言模型常规生成时，每做一次前向计算只能吐出一个 token，生成 N 个 token 就得串行跑 N 次大模型。推测解码（Speculative Decoding）让一个小模型先连续猜几个 token，再交给大模型一次并行检查，用小模型的便宜计算换取更少的大模型调用。

本项目复现了 Leviathan、Kalman 和 Matias（ICML 2023）在 [Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html) 中提出的[算法 1 `SpeculativeDecodingStep`](https://proceedings.mlr.press/v202/leviathan23a/leviathan23a.pdf#page=3)，主要解决两个问题：

1. **输出分布变不变**：在真实模型、浮点运算和多轮 KV 缓存回滚下，随机采样是否还和纯大模型同分布？换成 BF16 精度会怎样？
2. **实际能不能变快**：把小模型起草和大模型校验的时间都算进去，哪些硬件、模型组合和运行方式才能真正缩短总耗时？

## 方法与系统设计

### 1. 解码流程与原理

`speculative.py` 为小模型（草稿）和大模型（目标）各自维护一份 KV 缓存，每轮按以下流程循环：

```mermaid
flowchart LR
    A["预填充前缀"] --> B["小模型生成 ≤K 个候选"]
    B --> C{"大模型一次校验"}
    C -- "首次拒绝" --> D["回滚缓存，补 1 个替换词"]
    C -- "全部接受" --> E["全部保留，预算够则多生 1 词"]
    D --> F{"遇 EOS 或达到长度？"}
    E --> F
    F -- "继续" --> B
    F -- "结束" --> G["返回结果"]
```

**为什么输出分布不变**：记大模型分布为 $p$、小模型分布为 $q$。温度采样时，候选 $x$ 以 $\min(1, p(x)/q(x))$ 的概率直接接受；一旦拒绝，就把两份缓存截断回已接受的位置，并按剩余概率 $\max(p - q, 0)$ 归一化后补抽一个词。两条互斥路径的概率相加恰好还原目标分布：

$$
\Pr(Y=y\mid h) = \min(p(y), q(y)) + \max(p(y)-q(y), 0) = p(y).
$$

忽略浮点舍入时，输出分布与纯大模型完全一致（贪心模式则直接检查候选是不是大模型概率最高的词）。

**什么时候能真的变快**：记单个候选被接受的概率为 $\alpha$，小模型与大模型单步耗时比为 $c = t_q(1)/t_p(1)$，大模型一次校验 $K+1$ 个词与单步前向的耗时比为 $v(K+1) = t_p(K+1)/t_p(1)$。把实测校验耗时代入原论文公式，纯解码理论加速比为：

$$
\widehat{S}_{\mathrm{cal}} = \frac{\sum_{i=0}^{K}\alpha^i}{Kc + v(K+1)}.
$$

只有小模型足够快（即 $c$ 足够小）且并行校验没有明显变慢（即 $v$ 接近 1），省下来的大模型调用才能抵消额外开销。

### 2. 实现范围与项目结构

- **模型要求**：小模型和大模型必须使用完全一致的分词器与词表（`models.py` 加载时自动检查），已固定版本支持 SmolLM2、Qwen3 Base、GPT-2 三族共 9 个模型。
- **测试设置**：单条输入（`batch_size = 1`），无 top-k / top-p 截断；同时支持默认 `DynamicCache` Eager 模式与 `StaticCache + torch.compile` 编译模式；在 `prompts.json` 固定的 24 条提示（代码、新闻、故事各 8 条）上配对测速。

```text
speculative-decoding-reproduction/
├── models.py                  # 模型加载、分词器检查、动态/静态 KV 缓存与 torch.compile
├── baseline.py                # 纯大模型自回归基线
├── speculative.py             # 推测解码主循环、双缓存回滚与逐轮日志
├── verify.py                  # 基线贪心对齐与缓存误差检查
├── enumerate_distribution.py  # 无模型有理数精确枚举（含错误补采样反例）
├── verify_distribution.py     # 真实模型全词表校验与固定前缀抽样对照
├── benchmark.py               # 单步/批量微基准 (c, v) 与多模型配对测速
├── analyze.py / report.py     # 单组数据汇总、跨实验统计检验与绘图
├── prompts.json               # 固定的 24 条评测提示（由 prepare_prompts.py 抽样）
├── requirements*.txt          # 本地推理 / 云端 RTX 5090 / 统计绘图依赖
├── tests/                     # 43 项离线单元测试
├── docs/                      # 分布证明、实验设计与完整实验报告
└── results/                   # 验证记录、13 组原始实验日志与统计图表
```

深入阅读：[分布保持证明](docs/distribution.md) · [实验设计与复现命令](docs/experiment_design.md) · [完整实验报告](docs/experiment_report.md)

## 环境依赖与运行命令

### 1. 安装依赖

使用 Python 3.11 和 `uv` 安装本地 CPU 环境（`requirements.txt` 为本地推理依赖，`requirements-cloud.txt` 对应云端 RTX 5090，`requirements-analysis.txt` 用于统计绘图；GPU 安装方式见[实验设计与复现命令](docs/experiment_design.md#52-在新目录采集)）：

```bash
git clone https://github.com/ckk0120/speculative-decoding-reproduction.git
cd speculative-decoding-reproduction
uv venv --python 3.11
uv pip install --torch-backend cpu -r requirements.txt -r requirements-analysis.txt
```

### 2. 命令行运行与输出示例

默认运行 **SmolLM2-135M → 360M**（首次自动下载约 0.99 GB 权重，之后可加 `--offline`），可通过 `--pair`（`small` / `smol135` / `smol360` / `qwen06` / `qwen17` / `gpt2` / `gpt2m`）、`--dtype` 和 `--compile` 切换模型与运行方式：

```bash
# 贪心推测解码 vs 纯大模型基线
uv run python speculative.py --prompt "The capital of France is" --mode greedy --k 3 --max-new-tokens 24 --output tmp/speculative.json
uv run python baseline.py --offline --prompt "The capital of France is" --mode greedy --max-new-tokens 24 --output tmp/baseline.json

# 温度采样 / GPU 编译模式示例
uv run python speculative.py --offline --prompt "Once upon a time," --mode sample --temperature 0.8 --seed 42 --k 4 --max-new-tokens 64
uv run python speculative.py --device cuda --pair qwen06 --dtype bf16 --compile reduce-overhead --mode greedy --k 4 --max-new-tokens 64
```

本地 CPU 贪心运行（`results/verification/cpu-speculative.json`）的前三轮与对比结果：

```text
Prompt     : "The capital of France is"
Round 1    : draft [" the", " capital", " of"]  -> reject@0, replace [" Paris"]
Round 2    : draft [".", "\n", "\n"]            -> accept ["."], replace [" It"]
Round 3    : draft [" is", " the", " largest"]  -> all accept + bonus [" city"]
...
Completion : " Paris. It is the largest city in France and the second largest in Europe. It is also the most populous city in"
Summary    : 24/24 greedy exact match | target calls: 24 (baseline) -> 10 (speculative, 0.417/tok)
```

### 3. 在 Python 中调用

```python
from baseline import generate_baseline
from models import encode, load_pair
from speculative import generate_speculative

draft, target, tokenizer = load_pair(offline=True)
ids = encode(tokenizer, "The capital of France is", target.device)
base = generate_baseline(target, ids, mode="greedy", max_new_tokens=24)
spec = generate_speculative(draft, target, ids, k=3, mode="greedy", max_new_tokens=24)
print(base.token_ids == spec.token_ids, base.target_calls, spec.target_calls)
```

### 4. 运行验证与复现报告

```bash
# 1. 离线单元测试与精确有理数枚举（无需下载模型）
uv run python -m unittest discover -s tests -v
uv run python enumerate_distribution.py

# 2. 真实模型缓存验收与 12 组固定前缀抽样（共 98,304 次采样）
uv run python verify.py --offline --output tmp/verification.json
uv run python verify_distribution.py --offline --threads 1 --samples 4096 --seed 42 --output tmp/distribution.json

# 3. 从仓库已有的 11 组主实验日志重算统计表与 5 张图（无需 GPU 与模型）
uv run python report.py \
  results/gpu-small results/cpu-small results/gpu-bf16 results/gpu-smol135 results/gpu-smol360 \
  results/cloud-smol135 results/cloud-q06 results/cloud-q17 \
  results/cloud-gpt2 results/cloud-gpt2m results/cloud-q06-compiled \
  --output tmp/report
```

从头采集多模型性能数据或复现 128 词元长序列实验的命令见[实验设计与复现命令](docs/experiment_design.md#52-在新目录采集)。

## 实验结果

### 1. 正确性与分布保持验证

| 检查项 | 结果 |
| --- | --- |
| 基线与缓存检查（CPU / GPU） | 贪心输出与 Transformers 原生 `generate` **48/48** 一致，整段校验与回滚误差均在容差内 |
| 有理数精确枚举 | 225 对分布总变差距离均为 **0**，四种 K 下 31 条完整序列概率全与目标一致；错误重抽反例 TV = 1/8 |
| 真实模型分布对照（CPU / GPU） | FP32 多轮贪心 **192/192** 一致，180 项抽样最大偏差 1.76%（GPU）/ 2.25%（CPU），低于 3.95% 阈值 |

### 2. 跨平台性能与提速条件

11 组 64 词元主实验（92 个配置）都明显减少了大模型调用，但最终能不能变快取决于 $c$ 和 $v(K+1)$。下表列出 5 组代表性对比（贪心模式最佳实测 $K$，每组 24 条提示各测 3 次；三次输出与停止原因全一致才计为贪心一致）：

| 对比场景 | 草稿 → 目标 | 设备与运行方式 | K | 端到端加速比 [95% 区间] | 贪心一致提示数 |
| --- | --- | --- | ---: | ---: | ---: |
| 换硬件 | SmolLM2 135M → 360M | CPU 四线程，FP32，Eager | 1 | **1.224×** [1.100, 1.344] | 24/24 |
| 换硬件 | SmolLM2 135M → 360M | RTX 5060 Laptop，FP32，Eager | 1 | 0.800× [0.701, 0.903] | 24/24 |
| 换执行方式 | Qwen3 0.6B → 8B | RTX 5090，BF16，Eager | 1 | 0.859× [0.843, 0.877] | 14/24 |
| 换执行方式 | Qwen3 0.6B → 8B | RTX 5090，BF16，静态缓存 + 编译 | 4 | **1.473×** [1.392, 1.557] | 17/24 |
| 换浅草稿 | GPT-2 → GPT-2 XL | RTX 5090，BF16，Eager | 2 | **1.196×** [1.157, 1.235] | 13/24 |

![不同模型与硬件在贪心和温度采样下的端到端加速比随草稿长度的变化](results/report/figures/fig1_speedup_vs_k.png)

- **同样的模型，换硬件结论相反**：SmolLM2 在 CPU 下 $c = 0.522$，提速 **1.224×**；在 GPU 下 $c = 0.957$，反而变慢到 `0.800×`。
- **大参数差不一定自动提速**：Qwen3 0.6B → 8B 在 RTX 5090 默认 Eager 下只有 `0.859×`；开启 `StaticCache + torch.compile` 后提升到 **1.473×**（代码提示最高 **2.133×**），不编译时改用 12 层浅草稿 GPT-2 也能达到 **1.196×**。
- **BF16 精度差异与公式验证**：BF16 下会出现可重复的贪心输出差异；把实测 $v(K+1)$ 代入加速公式后，在 92 个配置上判断“能否提速”的准确率从 87.0% 升至 **95.7%**。

全部 13 组实测（13,080 次生成）、耗时拆解、任务与温度分析及原始验证数据见[完整实验报告](docs/experiment_report.md)、[主实验检验表](results/report/hypotheses.md)和[长序列复核](results/report-long/hypotheses.md)。

## 参考资料

- **复现论文**：Leviathan, Y., Kalman, M., & Matias, Y. (2023). [Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html). *ICML 2023*.
- **相关文献**：
  - Chen, C. et al. (2023). [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318).
  - Yan, M., Agarwal, S., & Venkataraman, S. (2025). [Decoding Speculative Decoding](https://aclanthology.org/2025.naacl-long.328/). *NAACL 2025*.
- **预训练模型**（版本固定在 `models.py`，仓库不含权重）：
  - SmolLM2（Apache-2.0）：[135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) · [360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) · [1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B)
  - Qwen3 Base（Apache-2.0）：[0.6B](https://huggingface.co/Qwen/Qwen3-0.6B-Base) · [1.7B](https://huggingface.co/Qwen/Qwen3-1.7B-Base) · [8B](https://huggingface.co/Qwen/Qwen3-8B-Base)
  - GPT-2（MIT）：[124M](https://huggingface.co/openai-community/gpt2) · [Medium](https://huggingface.co/openai-community/gpt2-medium) · [XL](https://huggingface.co/openai-community/gpt2-xl)
- **评测语料与主要依赖**：[HumanEval](https://huggingface.co/datasets/openai/openai_humaneval)、[AG News](https://huggingface.co/datasets/fancyzhx/ag_news)、[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)；基于 PyTorch、Hugging Face Transformers、NumPy、SciPy 和 Matplotlib 构建。
