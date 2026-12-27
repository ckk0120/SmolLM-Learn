# 推测解码分布保持与提速条件的受控实验设计

本文档说明本课题的受控实验方案。研究围绕 Leviathan et al. (ICML 2023) 的推测解码算法展开，在统一的双 KV 缓存实现上回答两个核心问题：

1. **分布无损性**：在真实语言模型、浮点计算和多轮缓存回滚下，随机采样是否保持目标分布？低精度执行会带来怎样的边界差异？
2. **提速条件**：目标前向调用次数的减少，在什么硬件瓶颈、模型层数比、草稿长度、任务类型、采样温度和执行引擎条件下才能转化为真实的端到端提速？

分布保持的数学证明与抽样方法见 [distribution.md](distribution.md)，全部实测结果与机制分析见 [experiment_report.md](experiment_report.md)。

---

## 1. 理论对照模型与事前假设

记单步条件接受率为 $\alpha = \text{accepted} / \text{tested}$，草稿与目标模型的单步前向耗时比为 $c = t_{\text{draft}}(1) / t_{\text{target}}(1)$，每轮起草长度为 $K$。原论文在各步接受独立同分布、且目标模型一次并行校验多个词元不增加耗时（$v \equiv 1$）的假设下，给出了理想加速比 $\hat{S}_{\text{ideal}}$。

在实际双缓存实现中，为省去每轮后的额外单步前向，目标模型从第 2 轮起会将上一轮的替换或额外词元与本轮 $K$ 个候选合并送入一次前向，因此常规轮次的并行校验长度为 $K+1$。实测表明，目标模型并行前向 $m$ 个词元相对单步前向往往存在耗时膨胀 $v(m) = t_{\text{target}}(m) / t_{\text{target}}(1)$。将其纳入分母后，得到更贴合实际系统的修正公式：

$$\hat{S}_{\text{ideal}} = \frac{1 - \alpha^{K+1}}{(1-\alpha)(Kc + 1)}, \qquad \hat{S}_{\text{cal}} = \frac{1 - \alpha^{K+1}}{(1-\alpha)\big(Kc + v(K+1)\big)}.$$

当 $\alpha = 1$ 时，分子按有限求和取极限 $K+1$。计算理论预测时，自动选用最接近该组生成中点上下文长度的微基准（`L=64` 或 `L=256`）及同次运行测得的 $\alpha$。若 $Kc + v(K+1) \ge (1-\alpha^{K+1})/(1-\alpha)$，则即便忽略预填充，纯解码阶段也没有加速空间。

基于该理论，在采集数据前固定以下待检验假设（$S_{\text{e2e}}$ 为端到端配对加速比，$S_{\text{dec}}$ 为纯解码配对加速比）：

| 编号 | 研究问题 | 零假设 $H_0$ | 备择假设 $H_1$ | 统计检验方法 |
| --- | --- | --- | --- | --- |
| **H0** | 固定前缀随机分布保持 | 各预设事件概率与拒绝率等于理论值 | 至少一项偏离 | 有理数枚举 + 全词表 TV + 180 项 Hoeffding 联合界 |
| **H1** | 推测解码是否减少目标调用 | $\mu(\text{calls/tok}) = 1$ | $\mu(\text{calls/tok}) < 1$ | 单侧配对 Wilcoxon（Holm 校正） |
| **H2** | 小参数差 + CPU 下能否提速 | $\text{median}(\log S_{\text{e2e}}) = 0$ | $\text{median}(\log S_{\text{e2e}}) \ne 0$ | 双侧配对 Wilcoxon（附 $S_{\text{dec}}$ 核查） |
| **H3** | 草稿长度 $K$ 对速度的影响 | $K \in \{1,2,4,8\}$ 下 $\log S_{\text{e2e}}$ 无差异 | 至少两组 $K$ 存在差异 | Friedman 多组检验（Holm 校正） |
| **H4a** | 语料来源对接受率的影响 | 代码、新闻、故事三组 $\alpha$ 无差异 | 至少两组存在差异 | Kruskal-Wallis 独立组检验（不预设高低） |
| **H4b** | 采样温度对接受率的影响 | $\alpha_{T=0} = \alpha_T$ | $\alpha_{T=0} > \alpha_T$ | 单侧配对 Wilcoxon（Holm 校正） |
| **H5** | 大参数差或干预云端组提速 | $\text{median}(\log S_{\text{e2e}}) \le 0$ | $\text{median}(\log S_{\text{e2e}}) > 0$ | 单侧配对 Wilcoxon（Holm 校正） |
| **H6** | 修正模型能否预测实测表现 | $\hat{S}_{\text{cal}}$ 与实测 $S_{\text{dec}}$ 无正相关 | $\rho > 0$（另报盈亏分类准确率） | 单侧 Spearman 秩相关 |

---

## 2. 实验范式与冻结测试集

实验采用**配对区组平衡设计**与**单变量桥接对照**：

- **配对测量**：每条固定前缀作为独立的实验单元，在同一个配对块内同时运行对照组（目标模型单独自回归基线）与 4 种处理水平（$K \in \{1, 2, 4, 8\}$），按同一前缀计算配对加速比，直接消除不同提示词长度和语义难度带来的个体波动。
- **区组平衡与冻结输入**：测试集按语料来源划分为 3 个等量区组（每组 8 条，共 24 条），由 [prepare_prompts.py](../prepare_prompts.py) 以固定种子 `42` 预先抽样并冻结在 [prompts.json](../prompts.json) 中：
  - 代码（`code`）：取自 [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) test 集，保留 SmolLM2 分词长度在 48–80 token 的完整函数前缀；
  - 新闻（`fact`）与故事（`story`）：分别取自 [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) test 与 [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) validation 中不少于 64 token 的样本，截取前 48 个 token。
- **统一推理口径**：全部实验固定单请求无填充（`batch_size = 1`）、全词表贪心或温度采样、不添加对话模板；主实验生成预算为 `max_new_tokens = 64`，云端 8B 组另增 `128` token 复核长序列影响。更换模型家族时保持原始文本不变并记录实际输入词元数。

---

## 3. 三阶段实验结构与处理矩阵

实验按“先验收正确性、再测底层硬件微基准、最后开展析因与因果对照”的顺序分三阶段推进。

### 阶段 0：正确性与分布保持前置验收

在主力 GPU（RTX 5060, FP32）上运行 [verify.py](../verify.py) 与 [verify_distribution.py](../verify_distribution.py)：首先验证单模型基线贪心输出与 Transformers 原生 `generate` 逐词一致、KV 缓存整段校验与回滚误差落在容差内（FP32 下 logits `≤ 1e-4`、概率 `≤ 1e-5`）；随后完成无模型精确有理数枚举、12 组真实前缀×温度的全词表数值积分、每组两路各 4,096 次实际抽样及多轮随机生成无缓存复算。扩展至 `BF16` 与其他模型对时，每次性能实验前同样记录缓存回滚误差，并对每个贪心配对检查逐词一致性，定位低精度数值分岔。

### 阶段 1：系统微基准（Micro-benchmark）

在每个实验目录正式生成之前，于已缓存上下文长度 $L = 64$ 与 $L = 256$ 下，独立重复测量草稿单步耗时 $d_1$、目标单步耗时 $t_1$（得出成本比 $c$）以及目标模型批量前向 $m \in \{1, 2, 3, 5, 9\}$ 的膨胀曲线 $v(m)$。这组测量与任务内容、采样温度无关，用来刻画硬件与模型架构的固有成本结构。

### 阶段 2：13 组正式性能与双维度因果干预实验

对照设计沿“本地小模型析因 → 硬件与精度单变量桥接 → 大尺度扩尺 → 架构与系统双维度因果干预”四层递进，确保相邻对比只改变一个核心因素：

| 实验 | 目录 | 模型对（草稿 → 目标） | 平台、精度与路径 | 温度与预算 | 检验目的 |
| --- | --- | --- | --- | --- | --- |
| **Exp 1 主析因** | `gpu-small` | `SmolLM2 135M→360M` (2.7×, 30L→32L) | RTX 5060, FP32, Eager | `T∈{0, 0.6, 0.8, 1}`, 64 tok | 在固定硬件与模型下独立估计 $K$、温度、语料的主效应与交互效应 |
| **Exp 2a 硬件桥接** | `cpu-small` | `SmolLM2 135M→360M` (2.7×) | CPU 4 线程, FP32, Eager | `T∈{0, 0.8}`, 64 tok | 同模型同精度比较 GPU 与算力受限 CPU 的 $c$、$v(m)$ 与提速边界 |
| **Exp 2b 精度桥接** | `gpu-bf16` | `SmolLM2 135M→360M` (2.7×) | RTX 5060, BF16, Eager | `T=0`, 64 tok | 隔离 FP32 与 BF16 的延迟差异，并量化低精度贪心数值分岔 |
| **Exp 3a 同族扩尺** | `gpu-smol135` / `gpu-smol360` | `SmolLM2 135M/360M→1.7B` (12.6×/4.7×, 30/32L→24L) | RTX 5060, BF16, Eager | `T∈{0, 0.8}`, 64 tok | 固定目标换不同草稿；检验“小模型层数更深”带来的调度代价 |
| **Exp 3b 云端扩尺** | `cloud-smol135`, `cloud-q06/q17` (`-long`) | 桥接 `SmolLM2 135M→1.7B`; 主测 `Qwen3 0.6B/1.7B→8B` (13.3×/4.7×, 28L→36L) | 独享 RTX 5090 (32 GB), BF16, Eager | `T∈{0, 0.8}`, 64 & 128 tok | 用同模型桥接主机差异，考察 8B 大尺度与 128 tok 长序列趋势 |
| **Exp 4a 浅草稿干预** | `cloud-gpt2` / `cloud-gpt2m` | `GPT-2 124M/355M→XL 1.5B` (12.5×/4.4×, 12/24L→48L) | 独享 RTX 5090, BF16, Eager | `T∈{0, 0.8}`, 64 tok | 保持 Eager 路径与相近参数差，把层数比 $L_d/L_t$ 压低至 `0.25`，并与 `24L` 对比 |
| **Exp 4b 编译态干预** | `cloud-q06-compiled` | `Qwen3 0.6B→8B` (13.3×, 28L→36L) | 独享 RTX 5090, BF16, `StaticCache + torch.compile` | `T∈{0, 0.8}`, 64 tok | 严格固定模型、硬件与提示词，仅消除 Eager 逐层调度开销 |

三个模型家族均在族内严格共享词表与输出维度（`SmolLM2` 为 49,152、`Qwen3-Base` 为 151,936、`GPT-2` 为 50,257），加载前由 [models.py](../models.py) 自动校验分词器映射与特殊符号一致性。

---

## 4. 变量体系与效度保障

### 4.1 变量分层

- **核心因变量（1 主 + 3 机制）**：
  1. 端到端配对加速比 `e2e_x`（含预填充的单 token 墙钟耗时比），作为评价实际提速的主指标；
  2. 条件接受率 `alpha`（`accepted / tested`，不含首次拒绝后被丢弃的草稿），对应理论公式中的 $\alpha$；
  3. 每词元目标调用数 `calls_per_token`（含首次预填充），衡量目标调用压缩程度；
  4. 分阶段单 token 耗时 `draft_ms` 与 `verify_ms`（缓存回滚已计入 `verify_ms`），直接解释时间流向。
- **稳健性核验与诊断指标**：全集总吞吐比 `pooled_e2e_x`（交叉核验几何平均）、剔除预填充的纯解码加速比 `decode_x`、双方均跑满预算子集的 `full_e2e_x` / `full_decode_x`、理论对照预测 `ideal_x` / `calibrated_x`，以及正确性闸门 `greedy_mismatches` 与 `one_token_eos`。

### 4.2 效度与偏差控制

- **计时边界与 1-token 早停保护**：单进程复用已加载模型，计时严格排除权重加载、分词编码、张量搬运和文件写入，CUDA 计时边界强制 `torch.cuda.synchronize()`。若某条生成在第 1 个词元就输出 EOS（预填充后零次解码前向），样本仍计入 `e2e_x` 与 `pooled_e2e_x`，但标记 `one_token_eos=1` 并自动排除出 `decode_x`、阶段耗时和理论拟合，避免退化样本扭曲纯解码指标。
- **反降频、随机化与环境隔离**：正式采集前预热约 30 s（混入稠密矩阵计算唤醒显卡）并检查是否陷入 `P8` 节能档；Windows 端通过 `prevent_windows_throttling()` 调用 Win32 API 锁定高优先级进程并禁用后台 EcoQoS 电源节流，防止低负载推理触发系统时钟降频。每个配对块内随机打乱 5 种方法的执行顺序，并在块前后采集 GPU `pstate`、SM/显存频率、温度与功耗以核查频漂；各 `(prompt, T, repeat, k)` 派生独立确定性种子，确保跨设备对比使用同一随机流；云端使用独享物理卡并支持 `--resume` 断点续跑。
- **防伪重复与统计口径**：贪心模式每前缀重复 3 次取中位数以消除偶发抖动，随机模式每前缀跑 5 个独立种子取均值，最终统计样本量严格按前缀计算（总体 $N=24$、每语料 $8$），不把重复次数混作独立样本。加速比汇总一律在对数尺度上取几何平均，避免算术平均向上偏误，并报告 5,000 次任务分层 Bootstrap 95% 置信区间、单配置配对置换检验及跨实验 Holm-Bonferroni 校正。

---

## 5. 复现运行与输出说明

在仓库根目录激活已安装 [requirements.txt](../requirements.txt) 与 [requirements-analysis.txt](../requirements-analysis.txt) 的虚拟环境即可复现全部实验（权重缓存就绪后可加 `--offline`，长实验中断可加 `--resume`）：

```powershell
# 0. GPU 正确性与分布保持前置验收
python verify.py --device cuda --output results/gpu-check.json
python verify_distribution.py --device cuda --samples 4096 --output results/gpu-distribution.json

# 1. 本地正式实验（RTX 5060 主析因 + CPU 对照 + BF16 桥接 + SmolLM2-1.7B 扩尺）
python benchmark.py --device cuda --temperatures 0 0.6 0.8 1 --output results/gpu-small
python benchmark.py --device cpu --threads 4 --output results/cpu-small
python benchmark.py --device cuda --dtype bf16 --temperatures 0 --output results/gpu-bf16
python benchmark.py --device cuda --dtype bf16 --pair smol135 --output results/gpu-smol135
python benchmark.py --device cuda --dtype bf16 --pair smol360 --output results/gpu-smol360

# 2. 云端独享 RTX 5090 正式实验（扩尺、128 tok 复核、浅草稿与编译态干预）
python benchmark.py --device cuda --dtype bf16 --pair smol135 --output results/cloud-smol135
python benchmark.py --device cuda --dtype bf16 --pair qwen06 --output results/cloud-q06
python benchmark.py --device cuda --dtype bf16 --pair qwen17 --output results/cloud-q17
python benchmark.py --device cuda --dtype bf16 --pair qwen06 --max-new-tokens 128 --output results/cloud-q06-long
python benchmark.py --device cuda --dtype bf16 --pair qwen17 --max-new-tokens 128 --output results/cloud-q17-long
python benchmark.py --device cuda --dtype bf16 --pair gpt2 --output results/cloud-gpt2
python benchmark.py --device cuda --dtype bf16 --pair gpt2m --output results/cloud-gpt2m
python benchmark.py --device cuda --dtype bf16 --pair qwen06 --compile reduce-overhead --output results/cloud-q06-compiled

# 3. 一键汇总跨实验假设检验（H1–H6）、GPU 频温核查与 5 张核心图
python report.py results/gpu-small results/cpu-small results/gpu-bf16 results/gpu-smol135 results/gpu-smol360 results/cloud-smol135 results/cloud-q06 results/cloud-q17 results/cloud-gpt2 results/cloud-gpt2m results/cloud-q06-compiled --output results/report
python report.py results/cloud-q06 results/cloud-q06-long results/cloud-q17 results/cloud-q17-long --output results/report-long
```

每次运行的目录产物与综合报告结构如下（用 `python analyze.py <dir>` 可随时从原始记录重算表格）：

| 文件 | 说明 |
| --- | --- |
| `config.json` | 硬件与软件版本、命令参数、缓存回滚误差、热身后 GPU 状态与 `L=64/256` 微基准原始耗时 |
| `blocks.jsonl` | 每个配对块的 5 种方法原始记录（按实际打乱顺序）及运行前后 GPU 频温与功耗遥测 |
| `prompts.csv` / `summary.csv` | 前缀级明细与分语料/`all` 汇总，含 Bootstrap 95% CI、配对置换检验 $p$ 值与 Spearman 相关 |
| `report/hypotheses.md` / `.csv` | 跨实验 H1–H6 正式统计检验表（含 Holm-Bonferroni 校正） |
| `report/gpu_health.csv` | 各 GPU 实验的 `P-State` 分布、SM 频率中位数/IQR、前后半程频漂与最高温度 |
| `report/figures/fig1..fig5.png` | 5 张核心图（加速比-$K$ 曲线、耗时拆解、微基准诊断、语料×温度效应、提速相图与理论对照） |
