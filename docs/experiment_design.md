# Leviathan 等人的推测解码（Speculative Decoding）算法复现——实验设计与复现步骤

实验以 Leviathan 等人（ICML 2023）的[算法 1 `SpeculativeDecodingStep`](https://proceedings.mlr.press/v202/leviathan23a/leviathan23a.pdf#page=3) 为复现对象。我们在统一的双 KV 缓存实现上研究以下两个问题。

1. **分布无损性**：在真实语言模型、浮点计算和多轮缓存回滚下，随机采样是否保持目标分布？低精度执行会带来怎样的边界差异？
2. **提速条件**：目标前向调用次数的减少，在什么硬件瓶颈、模型层数比、草稿长度、任务类型、采样温度和执行引擎条件下才能转化为真实的端到端提速？

分布保持的数学证明与抽样方法见 [distribution.md](distribution.md)，全部实测结果与机制分析见 [experiment_report.md](experiment_report.md)。

---

## 1. 理论对照模型与检验假设

记单步条件接受率为 $\alpha = \text{accepted} / \text{tested}$，草稿与目标模型的单步前向耗时比为 $c = t_{\text{draft}}(1) / t_{\text{target}}(1)$，每轮起草长度为 $K$。原论文在各步接受独立同分布、且目标模型一次并行校验多个词元不增加耗时（即 $v \equiv 1$ ）的假设下，给出了理想加速比 $\hat{S}_{\text{ideal}}$。

在实际双缓存实现中，为省去每轮后的额外单步前向，目标模型从第 2 轮起会将上一轮的替换或额外词元与本轮 $K$ 个候选合并送入一次前向，因此常规轮次的并行校验长度为 $K+1$。实测表明，目标模型并行前向 $m$ 个词元相对单步前向往往存在耗时膨胀 $v(m) = t_{\text{target}}(m) / t_{\text{target}}(1)$。将其纳入分母后，得到更贴合实际系统的修正公式：

$$
\hat{S}_{\text{ideal}} = \frac{1 - \alpha^{K+1}}{(1-\alpha)(Kc + 1)}, \qquad \hat{S}_{\text{cal}} = \frac{1 - \alpha^{K+1}}{(1-\alpha)\big(Kc + v(K+1)\big)}.
$$

当 $\alpha = 1$ 时，几何级数取值 $K+1$。计算理论预测时，自动选用最接近该组生成中点上下文长度的微基准（`L=64` 或 `L=256`）及同次运行测得的 $\alpha$。若 $Kc + v(K+1) \ge (1-\alpha^{K+1})/(1-\alpha)$，该近似模型预测纯解码不会提速。该判断依赖独立同分布假设和实测接受率，不构成实际系统的必要条件。

下表列出各项检验（其中 $S_{\text{e2e}}$ 为端到端配对加速比， $S_{\text{dec}}$ 为纯解码配对加速比）：

| 编号 | 研究问题 | 零假设 $H_0$ | 备择假设 $H_1$ | 统计检验方法 |
| --- | --- | --- | --- | --- |
| **H0** | 固定前缀随机分布保持 | 各预设事件概率与拒绝率等于理论值 | 至少一项偏离 | 有理数枚举 + 全词表 TV + 180 项 Hoeffding 联合界 |
| **H1** | 推测解码是否减少目标调用 | $\text{median}(\text{calls/tok}) = 1$ | $\text{median}(\text{calls/tok}) < 1$ | 单侧配对 Wilcoxon（Holm 校正） |
| **H2** | 小参数差 + CPU 下能否提速 | $\text{median}(\log S_{\text{e2e}}) = 0$ | $\text{median}(\log S_{\text{e2e}}) \ne 0$ | 双侧配对 Wilcoxon（附 $S_{\text{dec}}$ 核查） |
| **H3** | 草稿长度 $K$ 对速度的影响 | $K \in \lbrace 1,2,4,8\rbrace$ 下 $\log S_{\text{e2e}}$ 无差异 | 至少两组 $K$ 存在差异 | Friedman 多组检验（Holm 校正） |
| **H4a** | 语料来源对接受率的影响 | 代码、新闻、故事三组 $\alpha$ 无差异 | 至少两组存在差异 | Kruskal-Wallis 独立组检验（不预设高低） |
| **H4b** | 贪心与该组最高采样温度的接受率差异 | $\alpha_{T=0} = \alpha_T$ | $\alpha_{T=0} > \alpha_T$ | 单侧配对 Wilcoxon（Holm 校正） |
| **H5** | 各 GPU 组能否提速 | $\text{median}(\log S_{\text{e2e}}) \le 0$ | $\text{median}(\log S_{\text{e2e}}) > 0$ | 单侧配对 Wilcoxon（Holm 校正） |
| **H6** | 修正公式与样本内实测值的相关性 | $\hat{S}_{\text{cal}}$ 与实测 $S_{\text{dec}}$ 无正相关 | $\rho > 0$（另报盈亏分类准确率） | 单侧 Spearman 秩相关 |

---

## 2. 实验范式与冻结测试集

实验按提示词配对，按语料等量抽样：

- **配对测量**：每条固定前缀作为独立的实验单元，在同一个配对块内同时运行对照组（目标模型单独自回归基线）与 4 种处理水平（即 $K \in \lbrace 1, 2, 4, 8\rbrace$ ），按同一前缀计算配对加速比，减少不同提示词长度和语义难度带来的个体波动。
- **区组平衡与冻结输入**：测试集按语料来源划分为 3 个等量区组（每组 8 条，共 24 条），由 [prepare_prompts.py](../prepare_prompts.py) 以固定种子 `42` 从每个数据源接口返回的前 100 条以内筛选后抽样并冻结在 [prompts.json](../prompts.json) 中：
  - 代码（`code`）：取自 [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) test 集，保留 SmolLM2 分词长度在 48–80 token 的完整函数前缀；
  - 新闻（`fact`）与故事（`story`）：分别取自 [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) test 与 [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) validation 中不少于 64 token 的样本，截取前 48 个 token。
- **统一推理口径**：全部实验固定单请求无填充（`batch_size = 1`）、全词表贪心或温度采样、不添加对话模板；主实验生成预算为 `max_new_tokens = 64`，云端 8B 组另增 `128` token 复核长序列影响。更换模型家族时保持原始文本不变并记录实际输入词元数。

---

## 3. 三阶段实验结构与处理矩阵

实验按“先验收正确性、再测底层硬件微基准、最后比较各配置”的顺序分三阶段推进。

### 阶段 0：正确性与分布保持前置验收

在主力 GPU（RTX 5060, FP32）上运行 [verify.py](../verify.py) 与 [verify_distribution.py](../verify_distribution.py)：首先验证单模型基线贪心输出与 Transformers 原生 `generate` 逐词一致、KV 缓存整段校验与回滚误差落在容差内（FP32 下 logits `≤ 1e-4`、概率 `≤ 1e-5`）；随后完成无模型精确有理数枚举、12 组真实前缀×温度的全词表数值积分、每组两路各 4,096 次实际抽样及多轮随机生成无缓存复算。扩展至 `BF16` 与其他模型对时，每次性能实验前同样记录缓存回滚误差，并对每个贪心配对检查逐词一致性，记录低精度执行中的输出差异。

### 阶段 1：系统微基准（Micro-benchmark）

在每个实验目录正式生成之前，于已缓存上下文长度 $L = 64$ 与 $L = 256$ 下，独立重复测量草稿单步耗时 $d_1$、目标单步耗时 $t_1$（得出成本比 $c$）以及目标模型批量前向 $m \in \lbrace 1, 2, 3, 5, 9\rbrace$ 的膨胀曲线 $v(m)$。这组测量与任务内容、采样温度无关，用来刻画硬件与模型架构的固有成本结构。

### 阶段 2：13 组性能实验

[主分析](../results/report/hypotheses.md)含 11 组实验、92 个配置、11,160 次生成。[128 词元复核](../results/report-long/hypotheses.md)新增 2 组、16 个配置、1,920 次生成。一个配置由实验目录、温度和 K 确定。每个配对块内的基线执行一次，供四个 K 共享。长序列报告另引用两组短序列对照，因此不能将两份统计表的样本数相加。

只有 SmolLM2 135M→360M 在同一 GPU 上同时测过 FP32 与 BF16。GPT-2 更换草稿时同时改变了模型深度、宽度和参数量。Qwen3 编译组同时启用静态缓存和编译。实验支持比较这些配置的整体表现，无法拆出各因素的独立贡献。

| 实验 | 目录 | 模型对（草稿 → 目标） | 平台、精度与路径 | 温度与预算 | 检验目的 |
| --- | --- | --- | --- | --- | --- |
| **Exp 1 基础对照** | [gpu-small](../results/gpu-small/) | `SmolLM2 135M→360M` (2.7×, 30L→32L) | RTX 5060, FP32, Eager | `T∈{0, 0.6, 0.8, 1}`, 64 tok | 在固定硬件与模型下比较不同 $K$、温度与语料的表现，探索分组趋势 |
| **Exp 2a 硬件桥接** | [cpu-small](../results/cpu-small/) | `SmolLM2 135M→360M` (2.7×) | CPU 4 线程, FP32, Eager | `T∈{0, 0.8}`, 64 tok | 同模型同精度比较 GPU 与四线程 CPU 的 $c$ 与 $v(m)$ 及提速边界 |
| **Exp 2b 精度桥接** | [gpu-bf16](../results/gpu-bf16/) | `SmolLM2 135M→360M` (2.7×) | RTX 5060, BF16, Eager | `T=0`, 64 tok | 隔离 FP32 与 BF16 的延迟差异，并量化低精度贪心数值分岔 |
| **Exp 3a 同族扩尺** | [gpu-smol135](../results/gpu-smol135/) / [gpu-smol360](../results/gpu-smol360/) | `SmolLM2 135M/360M→1.7B` (12.6×/4.7×, 30/32L→24L) | RTX 5060, BF16, Eager | `T∈{0, 0.8}`, 64 tok | 固定目标换不同草稿；比较两种草稿的单步耗时和接受率 |
| **Exp 3b 云端扩尺** | [cloud-smol135](../results/cloud-smol135/), [cloud-q06](../results/cloud-q06/) / [cloud-q17](../results/cloud-q17/) / [cloud-q06-long](../results/cloud-q06-long/) / [cloud-q17-long](../results/cloud-q17-long/) | 桥接 `SmolLM2 135M→1.7B`; 主测 `Qwen3 0.6B/1.7B→8B` (13.3×/4.7×, 28L→36L) | 独享 RTX 5090 (32 GB), BF16, Eager | `T∈{0, 0.8}`, 64 & 128 tok | 用同模型桥接主机差异，考察 8B 大尺度与 128 tok 长序列趋势 |
| **Exp 4a 草稿对照** | [cloud-gpt2](../results/cloud-gpt2/) / [cloud-gpt2m](../results/cloud-gpt2m/) | `GPT-2 124M/355M→XL 1.5B` (12.5×/4.4×, 12/24L→48L) | 独享 RTX 5090, BF16, Eager | `T∈{0, 0.8}`, 64 tok | 固定目标与 Eager 路径，比较 12 层和 24 层草稿 |
| **Exp 4b 执行路径对照** | [cloud-q06-compiled](../results/cloud-q06-compiled/) | `Qwen3 0.6B→8B` (13.3×, 28L→36L) | 独享 RTX 5090, BF16, `StaticCache + torch.compile` | `T∈{0, 0.8}`, 64 tok | 严格固定模型、硬件与提示词，比较静态缓存加编译与动态缓存 Eager 的整体差异 |

[models.py](../models.py) 在族内核对分词器规则和特殊符号。三族模型的输出维度分别为 49,152、151,936 和 50,257。Qwen3 输出层含填充位置，两个解码器均使用完整输出层。

---

## 4. 变量体系与效度保障

### 4.1 变量分层

- **核心因变量（1 主 + 3 机制）**：
  1. 端到端配对加速比 `e2e_x`（含预填充的单 token 墙钟耗时比），作为评价实际提速的主指标；
  2. 条件接受率 `alpha`（`accepted / tested`，不含首次拒绝后被丢弃的草稿），对应理论公式中的 $\alpha$；
  3. 每词元目标调用数 `calls_per_token`（含首次预填充），衡量目标调用压缩程度；
  4. 分阶段单 token 耗时 `draft_ms` 与 `verify_ms`（缓存回滚已计入 `verify_ms`），直接解释时间流向。
- **稳健性核验与诊断指标**：全集总吞吐比 `pooled_e2e_x`（交叉核验几何平均）、剔除预填充的纯解码加速比 `decode_x`、双方均跑满预算子集的 `full_e2e_x` / `full_decode_x`、理论对照预测 `ideal_x` / `calibrated_x`，以及诊断字段 `greedy_mismatches` 与 `one_token_eos`。

### 4.2 效度与偏差控制

- **计时边界与 1-token 早停保护**：单进程复用已加载模型，计时严格排除权重加载、分词编码、张量搬运和文件写入，CUDA 计时边界强制 `torch.cuda.synchronize()`。若某条生成在第 1 个词元就输出 EOS（基线可能无需解码前向，推测路径仍可能起草或校验），样本仍计入 `e2e_x` 与 `pooled_e2e_x`，但标记 `one_token_eos=1` 并自动排除出 `decode_x`、阶段耗时和理论拟合，避免退化样本扭曲纯解码指标。
- **反降频、随机化与环境隔离**：正式采集前预热约 30 s（混入稠密矩阵计算唤醒显卡）并检查是否陷入 `P8` 节能档；Windows GPU 实验通过 `prevent_windows_throttling()` 调用 Win32 API 锁定高优先级进程并禁用后台 EcoQoS 电源节流，防止低负载推理触发系统时钟降频。每个配对块内随机打乱 5 种方法的执行顺序，并在块前后采集 GPU `pstate`、SM/显存频率、温度与功耗以核查频漂；各 `(prompt, T, repeat, k)` 派生独立确定性种子，跨设备使用相同种子，但不保证随机序列或浮点结果一致；云端使用独享物理卡并支持 `--resume` 断点续跑。
- **统计单位**。贪心模式对每条提示的三次配对指标取中位数。随机模式对五个种子的比值取几何平均，对其余指标取算术平均。提示间对加速比取几何平均，对接受率等取算术平均。总体最多 24 条提示，每类最多 8 条。置信区间按语料分层重采样 5,000 次，不含最优 K 的选择校正。
- **一致性分析**。`greedy_mismatches` 按配对次数计算。`matched_prompts` 按提示计数，要求该提示下每次贪心重复的 token ID 及停止原因都与对应基线相同。`matched_e2e_x` 仅在这些提示上汇总，空集留空。随机模式不计算这两项。满预算子集和一致子集的筛选条件不同。
- **统计检验**。单配置 CSV 对配对加速比的对数做双侧符号翻转检验。有效提示数不超过 16 时穷举全部符号组合，直接计算极端组合比例。超过 16 时随机抽 10,000 次，分子分母各加 1。Spearman 对并列值取平均秩，常数列留空。正式检验另见 H1–H6 表，主分析和长序列复核分别在各假设族内作 Holm 校正。Wilcoxon 的位置解释依赖配对差分布对称。H6 使用同一批提示与实测接受率，各点相关，名义 p 值只作参考。

---

## 5. 复现运行与输出说明

### 5.1 从已有数据重算

在仓库根目录按 [README](../README.md#环境依赖与运行命令) 创建虚拟环境。仅重算报告时，安装 [分析依赖](../requirements-analysis.txt) 即可。`report.py` 直接读取 `config.json` 和 `blocks.jsonl`，不依赖现存 CSV，也无需下载模型。以下命令只写 `tmp/`。若要刷新某次采集的两张 CSV，可另执行 `uv run python analyze.py <实验目录>`。

```bash
uv run python report.py results/gpu-small results/cpu-small results/gpu-bf16 results/gpu-smol135 results/gpu-smol360 results/cloud-smol135 results/cloud-q06 results/cloud-q17 results/cloud-gpt2 results/cloud-gpt2m results/cloud-q06-compiled --output tmp/report
uv run python report.py results/cloud-q06 results/cloud-q06-long results/cloud-q17 results/cloud-q17-long --output tmp/report-long
```

### 5.2 在新目录采集

本地性能实验使用 Python 3.11.18、PyTorch 2.9.1+cu128 和 RTX 5060 Laptop GPU 或四线程 CPU。云端使用 Python 3.12.3、PyTorch 2.8.0+cu128 和 RTX 5090。两端 Transformers 均为 4.57.6。CPU 独立验收的环境见对应 JSON。请在各自机器的独立虚拟环境执行相应安装命令。依赖文件固定 PyTorch 与主要模型库版本，未锁定所有传递依赖和驱动。

```bash
# 本地 GPU 环境
uv venv --python 3.11
uv pip install --torch-backend cu128 -r requirements.txt -r requirements-analysis.txt

# 云端 GPU 环境（在云端单独执行）
uv venv --python 3.12
uv pip install --torch-backend cu128 -r requirements-cloud.txt -r requirements-analysis.txt
```

下面两组命令分别在本地和云端运行。首次下载权重后可加 `--offline`。每轮采集使用新目录，例如将 `tmp/run-01` 统一改为 `tmp/run-02`。中断后仅在原实验参数及环境一致、日志完整到最后一行时加 `--resume`。采集完成后将各目录汇齐，按 5.1 的顺序将输入前缀 `results/` 替换为 `tmp/run-01/`，输出另选新目录。

```bash
# 0. GPU 正确性与分布保持前置验收
uv run python verify.py --device cuda --output tmp/run-01/gpu-check.json
uv run python verify_distribution.py --device cuda --samples 4096 --output tmp/run-01/gpu-distribution.json

# 1. 本地正式实验（RTX 5060 基础对照 + CPU 对照 + BF16 桥接 + SmolLM2-1.7B 扩尺）
uv run python benchmark.py --device cuda --temperatures 0 0.6 0.8 1 --output tmp/run-01/gpu-small
uv run python benchmark.py --device cpu --threads 4 --output tmp/run-01/cpu-small
uv run python benchmark.py --device cuda --dtype bf16 --temperatures 0 --output tmp/run-01/gpu-bf16
uv run python benchmark.py --device cuda --dtype bf16 --pair smol135 --output tmp/run-01/gpu-smol135
uv run python benchmark.py --device cuda --dtype bf16 --pair smol360 --output tmp/run-01/gpu-smol360

# 2. 云端独享 RTX 5090 正式实验（扩尺、128 tok 复核、浅草稿与执行路径对照）
uv run python benchmark.py --device cuda --dtype bf16 --pair smol135 --output tmp/run-01/cloud-smol135
uv run python benchmark.py --device cuda --dtype bf16 --pair qwen06 --output tmp/run-01/cloud-q06
uv run python benchmark.py --device cuda --dtype bf16 --pair qwen17 --output tmp/run-01/cloud-q17
uv run python benchmark.py --device cuda --dtype bf16 --pair qwen06 --max-new-tokens 128 --output tmp/run-01/cloud-q06-long
uv run python benchmark.py --device cuda --dtype bf16 --pair qwen17 --max-new-tokens 128 --output tmp/run-01/cloud-q17-long
uv run python benchmark.py --device cuda --dtype bf16 --pair gpt2 --output tmp/run-01/cloud-gpt2
uv run python benchmark.py --device cuda --dtype bf16 --pair gpt2m --output tmp/run-01/cloud-gpt2m
uv run python benchmark.py --device cuda --dtype bf16 --pair qwen06 --compile reduce-overhead --output tmp/run-01/cloud-q06-compiled
```

### 5.3 输出文件

[正确性记录](../results/verification/)按设备区分。`cpu-check.json` 和 `gpu-check.json` 保存基线与缓存验收结果，两个 `*-distribution.json` 保存分布检验结果，`cpu-speculative.json` 展示逐轮解码过程。下表列出各性能实验和统计报告的文件。

| 文件 | 说明 |
| --- | --- |
| `config.json` | 硬件与软件版本、命令参数、缓存回滚误差、热身后 GPU 状态与 `L=64/256` 微基准原始耗时 |
| `blocks.jsonl` | 每个配对块的 5 种方法原始记录（按实际打乱顺序）及运行前后 GPU 频温与功耗遥测 |
| `prompts.csv` / `summary.csv` | 前缀级明细与分语料/`all` 汇总，含 Bootstrap 95% CI、配对置换检验 $p$ 值与 Spearman 相关 |
| `report/hypotheses.md` / `.csv` | 跨实验 H1–H6 正式统计检验表（含 Holm-Bonferroni 校正） |
| `report/gpu_health.csv` | 各 GPU 实验的 `P-State` 分布、SM 频率中位数/IQR、前后半程频漂与最高温度 |
| `report/figures/fig1..fig5.png` | 5 张核心图（加速比-$K$ 曲线、耗时拆解、微基准诊断、语料×温度效应、提速相图与理论对照） |
