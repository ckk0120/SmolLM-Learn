# M5 推测解码的分布保持与提速条件

| 角色 | 姓名 | 学号 | 负责模块 |
| --- | --- | --- | --- |
| A | 待填 | 待填 | 模型加载、目标模型基线、逐位置概率与 KV 缓存接口 |
| B | 待填 | 待填 | 推测解码主循环、接受与拒绝、逐轮日志 |
| C | 待填 | 待填 | 分布保持推导、枚举验证与真实模型对照 |
| D | 待填 | 待填 | 性能评测、图表与提速条件分析 |

目标模型逐个生成 token 时，每一步都要执行一次前向计算。推测解码让小模型先提出 K 个候选，再由目标模型一次校验多个位置。我们将验证随机解码是否保持目标分布，并测量减少的目标调用能否抵消起草和校验的开销。

仓库提供 A 的单模型基线与双模型接口、B 的[推测解码实现](speculative.py)和 C 的[分布保持推导与验证](docs/distribution.md)。两种解码器自行维护 KV 缓存，贪心模式取最大 logit 的索引，随机模式在完整词表上按 `softmax(logits / temperature)` 采样。仅验收脚本用 Transformers 原生 `generate` 作贪心对照。

[性能实验设计](docs/experiment_design.md)用同一批前缀配对测量目标基线和四种草稿长度，分别回答调用减少了多少、起草和校验花了多久、包含预填充后是否真的更快；完整实测结果、统计检验与机制分析见[实验报告](docs/experiment_report.md)。

## 环境与运行

在仓库根目录执行。以下命令使用 Python 3.11、[uv](https://github.com/astral-sh/uv) 和 CPU 版 PyTorch。已建好虚拟环境时，从第三行开始即可。

```powershell
uv venv --python 3.11
uv pip install --torch-backend cpu -r requirements.txt
uv run python -m unittest discover -s tests -v
uv run python verify.py
```

单元测试使用随机初始化的小模型，无需下载权重。`verify.py` 首次运行会从 Hugging Face 下载两份基础模型权重，合计约 0.99 GB。默认缓存位于 `.cache/huggingface/hub/`，已设置 `HF_HOME` 或 `HF_HUB_CACHE` 时使用相应的公共缓存。缓存与虚拟环境均已从 Git 排除。

缓存就绪后可直接运行以下命令。首次只想跑 360M 基线时，去掉该命令的 `--offline` 即可，无需下载草稿模型。

```powershell
uv run python baseline.py --offline --prompt "The capital of France is" --mode greedy --max-new-tokens 16
uv run python baseline.py --offline --prompt "The capital of France is" --mode sample --temperature 0.8 --seed 42 --max-new-tokens 16
uv run python verify.py --offline --output results/verification.json
```

也可直接使用虚拟环境的 Python，例如 Windows 下的 `.\.venv\Scripts\python.exe baseline.py --offline`。命令行默认 `--device cpu --threads 4`，模型使用 FP32、评估模式和单条无填充输入。若单独安装了支持显卡的 PyTorch，可指定 `--device cuda`。这里的验收数据均来自 CPU。

## 运行性能实验

在安装了 CUDA 版 PyTorch 的环境中执行。第一次运行会下载所需权重，已有缓存时可加 `--offline`。每次实验指定一个新目录，程序会自动生成汇总表。

```powershell
python verify.py --device cuda --output results/gpu-check.json
python verify_distribution.py --device cuda --samples 4096 --output results/gpu-distribution.json
python benchmark.py --device cuda --temperatures 0 0.6 0.8 1 --output results/gpu-small
python benchmark.py --device cpu --threads 4 --output results/cpu-small
python report.py results/gpu-small results/cpu-small --output results/report
```

运行参数、单次试跑和扩展模型命令见[实验设计](docs/experiment_design.md)。先看 `summary.csv` 中 `task=all` 的 `e2e_x` 和区间，再核对 `pooled_e2e_x`、`full_e2e_x` 和 `greedy_mismatches`。加速比大于 1 表示提速。用 `python analyze.py results/gpu-small` 可从原始记录重算表格，用 `python report.py ... --output results/report` 可统一生成 H1–H6 假设检验、GPU 频温核查和 5 张核心图表（需额外安装 [requirements-analysis.txt](requirements-analysis.txt)）。

## 模型与分词器

| 用途 | 基础模型及许可证 | 固定版本 |
| --- | --- | --- |
| 草稿 | [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)，Apache-2.0 | [93efa2f](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) |
| 目标 | [HuggingFaceTB/SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M)，Apache-2.0 | [f8027fd](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/tree/f8027fd0eaeea54caa13c31d31b9fdc459c38b49) |

[models.py](models.py) 中的 `load_target()` 只加载目标模型与分词器。`load_pair()` 会核对两套完整的 token 到 ID 映射、特殊符号与分词后端配置，包括 BPE 合并顺序、规范化、预切分及解码规则，再用空白、中文、组合字符和特殊符号测试编解码。每个模型还会检查输入嵌入、输出词表和配置中的特殊 ID。检查不通过时停止加载。

实测两套词表均为 49,152 项，特殊 ID 为 0 到 16。BOS、EOS、UNK 均为 `<|endoftext|>`（ID 0），无专用 PAD。前缀按原文编码，不自动添加特殊符号。生成时仅检查新输出的 EOS。输入不能为空，前缀长度与生成预算之和最多为 8,192。

## 接口与联调

### B 的整段校验与回滚

输入 ID 均为与模型同设备的 `torch.long` 张量，形状为 `[1, T]`。`forward_tokens` 只接收尚未缓存的 token，返回 `[T, V]` 的 logits 和更新后的缓存。每行预测该位置的**下一个** token。`last_only=True` 只保留最后一行，缓存仍包含完整输入。

以下例子用固定候选模拟接受前 2 个 token 后拒绝第 3 个。替换内容用于测试缓存，实际补采样由 B 的主循环决定。

```python
from models import encode, forward_tokens, load_pair, probabilities, score_block, truncate_cache

draft, target, tok = load_pair(offline=True)
prefix = encode(tok, "The capital of France is", target.device)
candidates = encode(tok, " Paris, the capital city", target.device)
last, kv = forward_tokens(target, prefix, last_only=True)
start = kv.get_seq_length()
scores = score_block(target, kv, last[-1], candidates)
p = probabilities(scores, temperature=1.0)  # [K + 1, 49152]

accepted = 2
truncate_cache(kv, start + accepted)
replacement = encode(tok, " London", target.device)
next_rows, kv = forward_tokens(target, replacement, kv)
assert kv.get_seq_length() == start + accepted + replacement.size(1)
```

- `score_block` 执行一次目标前向并**原地追加**全部候选。第 0 行来自前缀的最后一行，`p[i]` 对应第 i 个候选（从 0 开始），`p[K]` 用于全部接受且仍有预算时的额外采样。
- `truncate_cache(kv, keep)` 接收包含前缀的绝对保留长度，原地截断所有层。保留 r 个候选后，`scores[r]` 就是替换前的下一步 logits。追加替换 token 后应使用新返回的末行。
- 草稿与目标模型各自维护缓存。回滚时根据各自实际已写入的 token 调整长度，只补算尚未写入的部分。两边的概率均可用 `probabilities` 计算，默认温度为 1，无 top-k 或 top-p 截断。

### C 与 D 的基线调用

```python
from baseline import generate_baseline
from models import encode, load_target

target, tok = load_target(offline=True)
ids = encode(tok, "The capital of France is", target.device)
result = generate_baseline(target, ids, mode="greedy", max_new_tokens=16)
print(result.token_ids)
print(result.to_dict())
```

[baseline.py](baseline.py) 输出 JSON。程序调用时，`generate_baseline` 返回 `DecodeResult`，可用 `to_dict()` 获取以下指标。

| 字段 | 统计口径 |
| --- | --- |
| `token_ids`、`output_tokens`、`stop_reason` | 只计新增 token，含生成的 EOS。遇 EOS 返回 `eos`，达到预算返回 `length`。CLI 的 `completion` 隐藏特殊符号，逐 token 比较请用 ID。 |
| `target_calls`、`target_calls_per_token` | 含首次前缀前向。基线生成 N 个 token 恰好调用 N 次，不为最后一个 token 多做前向。零预算调用 0 次，比值为 `null`。 |
| `proposed`、`accepted`、`acceptance_rate` | 基线无提议，前两项为 0，接受率无定义，输出 `null`。 |
| `prefill_s`、`decode_s` | 前者为首次前缀计算，后者含首个 token 的选择、后续前向与停止判断，单位为秒。 |
| `elapsed_s`、`tokens_per_s` | 两阶段时间之和，以及新增 token 数除以该时间。计时排除模型加载、文本编解码、设备搬运和打印。CUDA 在计时边界同步。 |

正式测速时在同一进程中复用已加载模型，预热后再重复计时，并统一设备、线程数、生成预算与解码模式。随机模式使用独立的随机数生成器。重复抽样时应更换 `seed`，固定种子只用于复现单次运行。

## B 的推测解码方法与流程

缓存好两个模型后，运行以下命令。首次下载时去掉 `--offline`。默认输入为 `The capital of France is`，用 `--prompt` 可更换。`--output` 可选，指定后会同时保存包含逐轮日志的 JSON。

```powershell
uv run python speculative.py --offline --mode greedy --k 3 --max-new-tokens 24 --output results/speculative.json
uv run python speculative.py --offline --mode sample --k 4 --temperature 0.8 --seed 42 --max-new-tokens 24
```

### 一轮如何生成多个 token

按原论文[算法 1](https://proceedings.mlr.press/v202/leviathan23a/leviathan23a.pdf)实现随机模式，另用贪心模式做逐 token 对照。记目标分布为 `p`，草稿分布为 `q`，两者使用相同的温度。

1. **连续起草。** 设剩余预算为 `R`。草稿模型逐个生成至多 `min(K, R)` 个候选，遇到 EOS 就停止起草。随机模式要保留每个位置的完整 `q`，因为拒绝后还需要其他词的概率。
2. **并行校验。** 目标模型一次前向取得多个位置的分数。第 `i` 行预测第 `i` 个候选，条件是已确认的前缀和它之前的候选。首轮的第 0 行来自前缀预填充。
3. **按顺序接受。** 贪心模式仅接受与目标 `argmax` 一致的候选。随机模式对候选 `x` 以 `min(1, p(x)/q(x))` 的概率接受。首次拒绝后，丢弃该位置及后续草稿；贪心时用目标 `argmax` 替换，随机时按 `max(p-q, 0)` 归一化后补采样。一次拒绝只补一个 token，随后重新起草。
4. **全接受与停止。** 若全部接受、尚有预算且未输出 EOS，使用最后一行目标分数再生成一个 token。只有实际输出的 EOS 会终止解码，候选 EOS 也可能被拒绝。达到预算时不再追加 token。零预算不会调用模型。

**缓存回滚。** 设本轮起草前的完整前缀长度为 `L`，首次拒绝前接受了 `r` 个候选。两份 KV 缓存都截断到 `L + r`。下一轮将替换 token 和新候选一起送入目标模型，避免额外的单步调用。全接受后，草稿缓存尚未写入最后一个候选，下一轮用它和额外 token 一起补齐。当最后一个候选会触发 EOS 或耗尽预算时，只需算出预测它的分数，无需再把它送入目标模型。

### 逐轮日志示例

下表取自 [SmolLM2 贪心运行记录](results/speculative.json)的前三轮。`K=3`，输出上限为 24，`rejected_at` 从 0 计数。表中均为 token ID。

| 轮次 | 草稿 `proposal_ids` | 接受数 | 处理 | 本轮输出 `output_ids` |
| --- | --- | ---: | --- | --- |
| 1 | `[260, 3575, 282]` | 0 | 首位拒绝，用 `7042` 替换 | `[7042]` |
| 2 | `[30, 198, 198]` | 1 | 中途拒绝，保留 `30`，补 `657` | `[30, 657]` |
| 3 | `[314, 260, 3995]` | 3 | 全接受，额外生成 `2240` | `[314, 260, 3995, 2240]` |

第 9 轮也全部接受，但剩余预算恰好是 3，因此 `bonus_id` 为 `null`。整次运行起草 27 个候选，接受 16 个，拒绝 5 个，剩下 6 个未经检查就被丢弃。草稿利用率为 `16/27 = 59.26%`，条件接受率为 `16/21 = 76.19%`。另有 5 个替换和 3 个额外 token，共输出 24 个。含预填充共调用目标模型 10 次，即每输出一个 token 调用 `10/24 ≈ 0.417` 次。单次样例用于核对算法与计数，不能据此判定端到端加速。

### C 与 D 的调用接口

```python
from models import encode, load_pair
from speculative import generate_speculative

draft, target, tok = load_pair(offline=True)
ids = encode(tok, "The capital of France is", target.device)
result = generate_speculative(draft, target, ids, k=3, mode="greedy", max_new_tokens=24)
print(result.token_ids, result.rounds[0])
print(result.to_dict())
```

`SpeculativeResult` 继承基线的 `DecodeResult`，`to_dict()` 保留基线全部字段。随机模式传入 `mode="sample", temperature=0.8, seed=42`。同一设备和配置可固定种子复现；与基线比较时应比较分布，不要求同种子下两者生成相同文本。

| 字段 | 推测解码统计口径 |
| --- | --- |
| `rounds` | 按时间排序。`prefix_length` 是含输入的轮前长度。`rejected_at`、`replacement_id`、`bonus_id` 不适用时为 `null`。按顺序拼接 `output_ids` 可还原 `token_ids`。 |
| `proposed`、`accepted` | 分母包括实际起草但因前面拒绝而丢弃的候选；分子只计接受的草稿，不含替换和额外 token。 |
| `tested`、`conditional_acceptance_rate` | 实际检验数等于接受数加首次拒绝次数。理论模型使用 `accepted / tested`，历史字段 `acceptance_rate` 仍表示 `accepted / proposed`。 |
| `target_calls` | 计实际目标前向，包含预填充。若首轮只需预填充即可判断唯一候选，该轮不增加调用。 |
| `prefill_s`、`decode_s` | 两个模型的前缀计算合计，以及之后的整个解码循环。加载、编解码和 JSON 序列化均不计入。 |
| `draft_s`、`verify_s` | 分别为补齐草稿缓存与起草、目标校验与接受决策及回滚耗时。顶层为逐轮之和，不含预填充。二者已包含在 `decode_s` 内，日志等开销另计在 `decode_s` 中。 |

[离线测试](tests/test_speculative.py)用固定转移表检查两种模式下的三条路径，并用随机初始化的 Llama 检查多轮缓存、贪心对齐和随机复现。只运行 B 的测试可用 `uv run python -m unittest discover -s tests -p test_speculative.py -v`。

## A 的验收结果

[验收脚本](verify.py) 在 Windows、Python 3.11.17、PyTorch 2.9.1+cpu、Transformers 4.57.6 和 4 个 CPU 线程下运行。完整配置、输入、输出 ID 与逐项误差见 [原始记录](results/verification.json)。

- **贪心解码**在英文事实补全、故事开头和 Python 代码补全中各生成 16 个 token，合计 **48/48** 个 ID 与原生 `generate(do_sample=False)` 一致。
- **随机采样**使用同一前缀、温度 0.8、种子 42，在同一设备重复两次，16 个输出 ID 全部相同。此项只验证可复现性，分布保持需要独立验证。
- **缓存与位置对齐测试**使用 5 个前缀 token 和 5 个候选，校验矩阵为 `[6, 49152]`。分别保留 0 个和 2 个候选，换用另外 2 个 token 续算，与禁用缓存的整段重算比较。下表为所有相关位置和词表项的最大绝对误差。

| 检查 | 135M logits | 135M 概率 | 360M logits | 360M 概率 |
| --- | ---: | ---: | ---: | ---: |
| 整段校验与无缓存重算 | 3.43e-5 | 5.59e-7 | 1.62e-5 | 1.19e-6 |
| 整段校验与逐步前向 | 3.17e-5 | 1.82e-6 | 2.38e-5 | 8.34e-7 |
| 保留 0 个后续算与重算 | 2.50e-5 | 1.34e-6 | 2.19e-5 | 1.18e-6 |
| 保留 2 个后续算与重算 | 2.77e-5 | 2.00e-6 | 2.34e-5 | 6.56e-7 |

验收使用绝对容差，logits 为 `1e-4`，概率为 `1e-5`，相对容差为 0。任何位置超限都会报错。[离线单元测试](tests/test_baseline.py) 另覆盖 K 为 1、2、4、8 时的位置对齐、截断到零、EOS、预算边界和分词器不匹配等情况。以上结果仅评价单模型基线与缓存接口，尚未测量推测解码加速比。

## C 的分布保持验证

给定同一前缀，候选被接受并直接输出的概率质量为 `min(p, q)`，拒绝后补采样贡献 `max(p - q, 0)`。**两项之和逐词等于目标分布 `p`。** 若拒绝后直接重抽 `p`，这条等式一般不成立。详见[单步推导、整条序列的证明与反例](docs/distribution.md)。

第一条命令仅需 Python 标准库。第二条使用 A 固定的两份模型权重，首次下载时去掉 `--offline`。脚本完成所有检查后才保存 JSON。

```powershell
uv run python enumerate_distribution.py
uv run python verify_distribution.py --offline --threads 1 --samples 4096 --seed 42 --output results/distribution.json
```

- [精确枚举](enumerate_distribution.py)用有理数核对三词元网格上的 **225 对分布**，包括 15 对完全相同和 24 对支持集不相交的分布。输出 TV 均为 0。预算为 4 时，`K=1、2、4、8` 各有 31 条完整输出，每条概率都与目标模型逐步生成一致。错误补采样反例的 TV 为 `1/8`。
- [真实模型对照](verify_distribution.py)使用 A 的三条提示词。原前缀和贪心续写 3 个词元后的前缀各测温度 0.8 与 1.0，共 12 组。每组复用该前缀的真实预填充结果，调用 A 和 B 的生成接口各抽样 4,096 次，每次生成 1 个词元，B 取 `K=1`。
- **多轮解码**直接运行两个模型。三条提示词在四个 K 下各生成 16 个词元，贪心输出与基线 **192/192** 个 ID 一致，停止原因也一致。随机模式取 `K=4`、温度 0.8，共 15 轮，包含 6 个额外词元。7 次拒绝与替换均通过无缓存复算检查。

### 12 组随机采样的结果

以下数据来自 [Windows 单线程 CPU 运行记录](results/distribution.json)。TV 表示总变差距离。前两行比较整个 49,152 词元的概率向量，第三行估计浮点权重的影响，最后一行检查实际生成器的抽样频率。

| 检查 | 结果 |
| --- | --- |
| 草稿与目标的 TV | 0.04921–0.40044 |
| FP64 归一化后，接受与补采样的合成分布相对目标的 TV | 最大 2.93e-16 |
| 按 B 的原始 FP32 权重计算接受阈值和正残差时，估计的 TV | 最大 2.50e-6 |
| 对目标概率的最大频率偏差 | A 为 1.52 个百分点，B 为 2.25 个百分点，拒绝率偏差为 1.17 个百分点 |

180 项频率检查均未超过 3.95 个百分点的联合阈值。这个结果支持所测前缀上的分布一致性，有限样本无法排除更小的偏差。理论证明、浮点诊断和实际抽样各自检验的内容见[检验方法](docs/distribution.md)。复用前缀的运行时间不能用于判断加速比。

## 参考资料与开源依赖

- Leviathan、Kalman、Matias，[Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html)，ICML 2023。
- [PyTorch](https://github.com/pytorch/pytorch/blob/v2.9.1/LICENSE)（BSD-3-Clause）提供张量运算和采样。
- [Transformers](https://github.com/huggingface/transformers)、[Tokenizers](https://github.com/huggingface/tokenizers)、[Hugging Face Hub](https://github.com/huggingface/huggingface_hub) 和 [Safetensors](https://github.com/safetensors/safetensors) 均使用 Apache-2.0 许可证。KV 截断调用 Transformers 的 [DynamicCache.crop](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/cache_utils.py)。依赖版本见 [requirements.txt](requirements.txt)。
