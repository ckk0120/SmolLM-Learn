# Leviathan 等人的推测解码（Speculative Decoding）算法复现与评测

## 小组成员与分工

| 角色 | 姓名 | 学号 | 负责模块 |
| --- | --- | --- | --- |
| A | 崔可喻 | 241830176 | [模型加载与 KV 缓存](models.py)、[自回归基线](baseline.py)、[逐位置概率验证](verify.py) |
| B | 熊雅琪 | 241850114 | [推测解码](speculative.py)的接受与拒绝、双缓存回滚、逐轮日志及[路径测试](tests/test_speculative.py) |
| C | 郭佳荣 | 241276030 | [分布保持推导](docs/distribution.md)、[精确枚举](enumerate_distribution.py)、[真实模型对照](verify_distribution.py) |
| D | 程心妍 | 241850152 | [多模型配对评测](benchmark.py)、[统计分析](analyze.py)、[图表生成](report.py)与提速条件分析 |

[快速开始](#快速开始) · [验证解码正确性](#验证解码正确性) · [性能评测](#性能评测) · [实验结果](#实验结果) · [完整报告](docs/experiment_report.md) · [参考资料与许可](#参考资料与许可)

## 选题背景与方法

我们复现了 Leviathan、Kalman 和 Matias 在 ICML 2023 论文 [Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html) 中提出的[算法 1 `SpeculativeDecodingStep`](https://proceedings.mlr.press/v202/leviathan23a/leviathan23a.pdf#page=3)。[解码器](speculative.py)反复执行这一步，直到生成结束标记或用完词元预算。SmolLM2、Qwen3 和 GPT-2 是本项目用来评测该算法的预训练模型。

自回归语言模型通常每次前向计算只生成一个词元。推测解码（Speculative Decoding）让小模型先起草一段续写，再由大模型并行校验。随机采样时，这样做能否保持大模型的输出分布？算上起草和校验的开销，哪些模型和设备组合能真正缩短生成时间？

默认配置使用 **SmolLM2-135M 起草，SmolLM2-360M 校验**。草稿模型每轮提出至多 `K` 个候选词元，目标模型一次为多个位置打分。首次拒绝时，解码器丢弃未通过的候选及其后缀，回滚两份 KV 缓存，再补出一个词元。全部接受且预算允许时，目标模型额外生成一个词元。

贪心模式逐个比较候选与目标模型的最高概率词元。温度采样模式通过拒绝采样和正残差补采样保持目标分布。我们用[精确枚举与真实模型对照](#验证解码正确性)检验正确性，再用同一批提示做[配对测速](#性能评测)。例如，同一对 SmolLM2 在四线程 CPU 上的加速比为 **1.224×**，在 RTX 5060 Laptop GPU 上为 **0.800×**（FP32、贪心、K=1）。

## 快速开始

### 1. 安装环境

以下命令使用 [uv](https://github.com/astral-sh/uv) 和 Python 3.11。[推理依赖](requirements.txt)固定了 PyTorch 2.9.1 和 Transformers 4.57.6，[分析依赖](requirements-analysis.txt)用于统计检验和绘图。已有仓库时从 `uv venv` 开始。使用 CUDA 请参阅 [GPU 安装与运行说明](docs/experiment_design.md#52-在新目录采集)。

```bash
git clone https://github.com/ckk0120/speculative-decoding-reproduction.git
cd speculative-decoding-reproduction
uv venv --python 3.11
uv pip install --torch-backend cpu -r requirements.txt -r requirements-analysis.txt
```

**不下载模型也能复核结果。** 在根目录执行 `python enumerate_distribution.py` 即可用 Python 3.11 标准库验证算法。如果只想[从已有日志生成报告](#从已有日志生成报告)，可将上面的安装命令换成 `uv pip install -r requirements-analysis.txt`。

### 2. 生成第一段文本

```bash
uv run python speculative.py --prompt "The capital of France is" --mode greedy --k 3 --max-new-tokens 24 --output tmp/speculative.json
```

首次运行会从 Hugging Face 下载约 0.99 GB 的模型权重。默认缓存目录为 `.cache/huggingface/hub/`，也支持 `HF_HOME` 和 `HF_HUB_CACHE`。缓存就绪后可加 `--offline`。

程序在终端打印 JSON，并将完整记录写入 `tmp/speculative.json`。查看 `completion` 可读到续写文本，展开 `rounds` 可追踪每轮的提议、拒绝位置、替换词元与额外词元。

### 3. 与目标模型单独生成对比

使用相同的提示词、生成预算和贪心模式运行基线。

```bash
uv run python baseline.py --offline --prompt "The capital of France is" --mode greedy --max-new-tokens 24 --output tmp/baseline.json
```

在[这次 CPU 示例](results/verification/cpu-speculative.json)中，两种方式生成的 24 个词元完全一致。推测解码用了 10 次目标模型前向计算，基线用了 24 次。草稿模型本身也需要时间，实际提速要通过[配对评测](#性能评测)衡量。

| 想了解什么 | 查看 JSON 字段 |
| --- | --- |
| 两路贪心输出是否一致 | 比较 `token_ids` 和 `stop_reason`，包括生成的 EOS |
| 目标模型调用了多少次 | `target_calls` 含首次前缀计算，`target_calls_per_token` 为每个新增词元的平均调用次数 |
| 草稿有多少被采用 | `acceptance_rate` 为接受数除以全部提议数，`conditional_acceptance_rate` 只以实际检验的提议为分母 |
| 时间花在哪里 | `prefill_s` 和 `decode_s` 分别为预填充与解码耗时，`draft_s` 和 `verify_s` 是解码阶段的两项明细 |

### 4. 尝试随机采样

```bash
uv run python speculative.py --offline --prompt "Once upon a time," --mode sample --temperature 0.8 --seed 42 --k 4 --max-new-tokens 64
```

`--k` 控制每轮最多起草多少个词元，`--max-new-tokens` 限制整段续写长度。`--temperature` 和 `--seed` 用于随机采样。两种解码器消耗随机数的顺序不同，同一种子也可能生成不同文本。要验证采样是否保持目标分布，请使用下面的分布检验。

## 验证解码正确性

单元测试使用随机初始化的小模型和固定转移表。精确枚举检查小词表上的所有候选、接受和补采样分支。两者都可以离线运行。

```bash
uv run python -m unittest discover -s tests -v
uv run python enumerate_distribution.py
```

完成首次模型下载后，可进一步运行真实模型验证。第二条命令对 12 组前缀和温度组合分别执行两路采样，共 98,304 次单词元生成，耗时较长。

```bash
uv run python verify.py --offline --output tmp/verification.json
uv run python verify_distribution.py --offline --threads 1 --samples 4096 --seed 42 --output tmp/distribution.json
```

| 验证内容 | 仓库中的结果 |
| --- | --- |
| 基线与缓存（[CPU](results/verification/cpu-check.json) · [GPU](results/verification/gpu-check.json)） | 贪心输出与 Transformers 原生生成 48/48 个词元一致，整段校验与回滚误差均在容差内 |
| [精确枚举](docs/distribution.md) | 225 对分布的总变差距离均为 0，四种 K 下的完整序列概率均与目标一致 |
| 真实模型对照（[CPU](results/verification/cpu-distribution.json) · [GPU](results/verification/gpu-distribution.json)） | FP32 多轮贪心输出 192/192 个词元一致，180 项抽样检查均未超过联合阈值 |

有限抽样只能检验所选事件及前缀。完整证明、错误补采样的反例和检验阈值见[分布保持推导](docs/distribution.md)。

## 性能评测

### 从已有日志生成报告

仓库包含 13 组实验的原始记录。下列命令读取 11 组 64 词元主实验的 `config.json` 和 `blocks.jsonl`，生成假设检验表、GPU 遥测汇总及五张图。无需 GPU 或模型权重，输出位于 `tmp/report/`。

```bash
uv run python report.py results/gpu-small results/cpu-small results/gpu-bf16 results/gpu-smol135 results/gpu-smol360 results/cloud-smol135 results/cloud-q06 results/cloud-q17 results/cloud-gpt2 results/cloud-gpt2m results/cloud-q06-compiled --output tmp/report
```

另外两组实验将生成预算增加到 128 个词元。对应命令和完整模型矩阵见[实验设计与复现](docs/experiment_design.md)。

### 在本机采集数据

下面的 CPU 示例从代码、新闻和故事三类语料中各取一条提示，运行基线和 `K=1、2、4、8` 四种推测配置。该命令适合检查运行流程，正式测速请使用[完整实验参数](docs/experiment_design.md#52-在新目录采集)。

```bash
uv run python benchmark.py --device cpu --offline --threads 4 --per-task 1 --temperatures 0 0.8 --greedy-runs 1 --sample-runs 1 --micro-runs 1 --warmup-s 0 --max-new-tokens 8 --output tmp/smoke-01
```

每次新实验都需要一个尚未使用的输出目录。中断后可在原命令末尾加 `--resume` 续跑。若只需从日志重算 CSV，可运行 `uv run python analyze.py tmp/smoke-01`。

先打开 `summary.csv`，选择 `task=all` 的行。**`e2e_x` 大于 1 表示提速，小于 1 表示减速**。它比较两路生成每个新增词元的平均耗时，包含预填充。`decode_x` 排除预填充。贪心模式下还应检查 `greedy_mismatches`，并用 `matched_prompts` 和 `matched_e2e_x` 了解输出完全一致的子集。

## 实验结果

**减少目标调用次数并不保证端到端提速。** 同一对 SmolLM2 在四线程 CPU 和 RTX 5060 Laptop GPU 上，每个新增词元都只需 0.697 次目标调用，但前者提速，后者减速。两台设备上草稿模型相对目标模型的单步耗时比分别为 0.522 和 0.957。

下表按各组贪心模式下的最佳实测 K 汇总，生成预算为 64 个词元。每组包含 24 条提示，每条重复三次。三次的词元 ID 和停止原因均与基线一致，才计为一条匹配提示。

| 草稿 → 目标 | 设备与执行方式 | K | 端到端加速比 [95% 区间] | 匹配提示 |
| --- | --- | ---: | ---: | ---: |
| [SmolLM2 135M → 360M](results/cpu-small/summary.csv) | CPU 四线程，FP32 | 1 | 1.224× [1.100, 1.344] | 24/24 |
| [SmolLM2 135M → 360M](results/gpu-small/summary.csv) | RTX 5060 Laptop，FP32 | 1 | 0.800× [0.701, 0.903] | 24/24 |
| [GPT-2 → GPT-2 XL](results/cloud-gpt2/summary.csv) | RTX 5090，BF16 | 2 | 1.196× [1.157, 1.235] | 13/24 |
| [Qwen3 0.6B → 8B](results/cloud-q06-compiled/summary.csv) | RTX 5090，BF16，静态缓存与编译 | 4 | 1.473× [1.392, 1.557] | 17/24 |

![不同模型与硬件在贪心和温度采样下的端到端加速比随草稿长度的变化](results/report/figures/fig1_speedup_vs_k.png)

BF16 下部分贪心输出发生了变化。编译版 Qwen3 在 17 条匹配提示上的加速比为 1.522×，这个事后筛选的结果只用于敏感性分析。更多数据见[主实验统计表](results/report/hypotheses.md)、[长序列复核](results/report-long/hypotheses.md)和[完整实验报告](docs/experiment_report.md)。

## 仓库结构

| 模块 | 功能 |
| --- | --- |
| [models.py](models.py) | 固定模型版本、核对分词器、管理动态和静态 KV 缓存 |
| [baseline.py](baseline.py) · [speculative.py](speculative.py) | 自回归基线、推测解码与逐轮日志 |
| [verify.py](verify.py) · [enumerate_distribution.py](enumerate_distribution.py) · [verify_distribution.py](verify_distribution.py) | 缓存验证、精确枚举和真实模型分布检验 |
| [benchmark.py](benchmark.py) · [analyze.py](analyze.py) · [report.py](report.py) | 配对测速、统计汇总和绘图 |
| [prompts.json](prompts.json) · [prepare_prompts.py](prepare_prompts.py) | 固定的 24 条评测提示及其抽样脚本 |
| [tests/](tests/) | 离线单元测试，覆盖解码、缓存、分布和评测流程 |
| [docs/](docs/) | [分布推导](docs/distribution.md)、[实验设计与复现命令](docs/experiment_design.md)、[实验报告](docs/experiment_report.md) |
| [results/](results/) | [正确性记录](results/verification/)、13 组性能日志与汇总表、[主实验图表](results/report/figures/)和[长序列图表](results/report-long/figures/) |

本地虚拟环境放在 `.venv/`，模型默认缓存在 `.cache/`，新实验和重算结果写入 `tmp/`。这些目录已由 [.gitignore](.gitignore) 排除。复现时直接使用仓库中的 `prompts.json`，重新运行 `prepare_prompts.py` 会从线上取样并覆盖它。

<details>
<summary>在 Python 中调用两种解码器</summary>

```python
from baseline import generate_baseline
from models import encode, load_pair
from speculative import generate_speculative

draft, target, tokenizer = load_pair(offline=True)
ids = encode(tokenizer, "The capital of France is", target.device)
options = dict(mode="greedy", max_new_tokens=24)

base = generate_baseline(target, ids, **options)
spec = generate_speculative(draft, target, ids, k=3, **options)
print(tokenizer.decode(spec.token_ids, skip_special_tokens=True))
print(base.token_ids == spec.token_ids and base.stop_reason == spec.stop_reason)
print(base.target_calls, spec.target_calls)
```

首次使用时将 `offline=True` 改为 `False` 以下载权重。两个生成接口均返回新增词元，不含输入前缀。`spec.rounds` 保存逐轮记录，`spec.to_dict()` 返回可序列化的结果。

</details>

## 参考资料与许可

### 论文

1. Leviathan 等（ICML 2023），[Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html)。本项目复现其推测解码算法，并用实测校验耗时修正理想加速比公式。
2. Chen 等（2023），[Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)。用于对照拒绝采样与分布保持原理。
3. Yan 等（NAACL 2025），[Decoding Speculative Decoding](https://aclanthology.org/2025.naacl-long.328/)。用于分析草稿延迟与接受率的权衡。

### 预训练模型

[models.py](models.py) 的 `MODEL_REVISIONS` 固定了下列模型的版本。仓库不包含模型权重。

| 模型系列 | Hugging Face 模型卡 | 许可证 |
| --- | --- | --- |
| SmolLM2 | [135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) · [360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) · [1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B) | Apache-2.0 |
| Qwen3 Base | [0.6B](https://huggingface.co/Qwen/Qwen3-0.6B-Base) · [1.7B](https://huggingface.co/Qwen/Qwen3-1.7B-Base) · [8B](https://huggingface.co/Qwen/Qwen3-8B-Base) | Apache-2.0 |
| GPT-2 | [GPT-2](https://huggingface.co/openai-community/gpt2) · [Medium](https://huggingface.co/openai-community/gpt2-medium) · [XL](https://huggingface.co/openai-community/gpt2-xl) | 模型卡标注 MIT，原项目见 [Modified MIT License](https://github.com/openai/gpt-2/blob/master/LICENSE) |

### 开源工具与评测语料

- 推理使用 [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE)（BSD 风格），以及 Apache-2.0 许可的 [Transformers](https://github.com/huggingface/transformers)、[Tokenizers](https://github.com/huggingface/tokenizers)、[Hugging Face Hub](https://github.com/huggingface/huggingface_hub) 和 [Safetensors](https://github.com/safetensors/safetensors)。
- 分析使用 [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) 和 [SciPy](https://github.com/scipy/scipy)（BSD-3-Clause），绘图使用 [Matplotlib](https://matplotlib.org/stable/project/license.html)（Matplotlib License）。环境管理工具 [uv](https://github.com/astral-sh/uv#license) 采用 MIT 或 Apache-2.0。
- 评测提示来自 [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval)（MIT）、[AG News](https://huggingface.co/datasets/fancyzhx/ag_news)（数据卡标注 `unknown`，说明用于研究及非商业活动）和 [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)（CDLA-Sharing-1.0）。每类取 8 条前缀，[实验设计](docs/experiment_design.md#2-实验范式与冻结测试集)记录了筛选和截取方法。
