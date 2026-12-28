# 实验统计检验与诊断汇总

## 1. 纳入分析的实验目录

| 目录 | 配置说明 | 选用微基准长度 | c | v(2) | v(3) | v(5) | v(9) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpu-small` | SmolLM2 135M->360M (RTX 5060, FP32) | 64 | 0.957 | 0.97 | 0.97 | 0.97 | 0.97 |
| `cpu-small` | SmolLM2 135M->360M (CPU-4T, FP32) | 64 | 0.522 | 0.69 | 0.96 | 1.19 | 1.40 |
| `gpu-bf16` | SmolLM2 135M->360M (RTX 5060, BF16) | 64 | 0.951 | 0.92 | 0.91 | 0.93 | 0.92 |
| `gpu-smol135` | SmolLM2 135M->1.7B (RTX 5060, BF16) | 64 | 1.700 | 1.18 | 1.17 | 1.18 | 1.18 |
| `gpu-smol360` | SmolLM2 360M->1.7B (RTX 5060, BF16) | 64 | 2.062 | 1.16 | 1.15 | 1.17 | 1.16 |
| `cloud-smol135` | SmolLM2 135M->1.7B (RTX 5090, BF16) | 64 | 1.212 | 1.12 | 1.12 | 1.12 | 1.13 |
| `cloud-q06` | Qwen3 0.6B->8B (RTX 5090, BF16) | 64 | 0.753 | 1.18 | 1.18 | 1.18 | 1.18 |
| `cloud-q17` | Qwen3 1.7B->8B (RTX 5090, BF16) | 64 | 0.778 | 1.19 | 1.19 | 1.19 | 1.19 |
| `cloud-gpt2` | GPT-2 124M->1.5B (RTX 5090, BF16) | 64 | 0.269 | 1.18 | 1.18 | 1.19 | 1.20 |
| `cloud-gpt2m` | GPT-2 355M->1.5B (RTX 5090, BF16) | 64 | 0.508 | 1.19 | 1.19 | 1.19 | 1.20 |
| `cloud-q06-compiled` | Qwen3 0.6B->8B (RTX 5090, BF16, compile) | 64 | 0.222 | 1.00 | 1.00 | 1.04 | 1.05 |

## 2. GPU 频率与温度稳定性核查

| 目录 | 采样数 | P-State 分布 | P8 次数 | SM 中位(MHz) | SM IQR | 前后半程频漂(%) | 最高温度(°C) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `gpu-small` | 864 | P0:704; P2:121; P4:39 | 0 | 2812 | 0 | +0.0 | 63 |
| `gpu-bf16` | 144 | P0:140; P2:4 | 0 | 2820 | 8 | +0.0 | 60 |
| `gpu-smol135` | 384 | P0:234; P2:102; P4:48 | 0 | 2812 | 8 | +0.0 | 68 |
| `gpu-smol360` | 384 | P0:243; P2:70; P4:71 | 0 | 2812 | 15 | +0.2 | 68 |
| `cloud-smol135` | 384 | P1:384 | 0 | 2910 | 15 | +0.0 | 46 |
| `cloud-q06` | 384 | P1:384 | 0 | 2895 | 8 | +0.0 | 56 |
| `cloud-q17` | 384 | P1:384 | 0 | 2880 | 7 | -0.2 | 57 |
| `cloud-gpt2` | 384 | P1:384 | 0 | 2895 | 0 | +0.0 | 47 |
| `cloud-gpt2m` | 384 | P1:384 | 0 | 2895 | 0 | +0.0 | 47 |
| `cloud-q06-compiled` | 384 | P1:384 | 0 | 2880 | 8 | +0.0 | 63 |

## 3. 假设检验结果（H1–H6，含 Holm-Bonferroni 校正）

H1–H5 的样本单位为提示词。H6 复用相同提示词和模型，其相关系数和分类准确率用于样本内描述，名义 p 值未校正观测间依赖。

| 假设 | 目录 | 条件 | 检验方法 | N | 估计值 | 原始 p | Holm p | 效应量 | 备注 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **H1** | `gpu-small` | T=0, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.697 | 0.0004881 | 0.005758 | -0.968 | t-test p=4.401e-05 |
| **H5** | `gpu-small` | T=0, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.800 | 0.9994 | 1 | -0.675 | t-test p=0.9985 |
| **H1** | `gpu-small` | T=0, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.584 | 0.0004798 | 0.005758 | -1.165 | t-test p=4.086e-06 |
| **H5** | `gpu-small` | T=0, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 0.737 | 1 | 1 | -0.960 | t-test p=1 |
| **H1** | `gpu-small` | T=0, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.497 | 0.0005026 | 0.005758 | -1.280 | t-test p=1.07e-06 |
| **H5** | `gpu-small` | T=0, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.587 | 1 | 1 | -1.532 | t-test p=1 |
| **H1** | `gpu-small` | T=0, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.450 | 0.000496 | 0.005758 | -1.325 | t-test p=6.325e-07 |
| **H5** | `gpu-small` | T=0, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.456 | 1 | 1 | -1.683 | t-test p=1 |
| **H1** | `gpu-small` | T=0.6, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.694 | 0.0001582 | 0.003322 | -1.281 | t-test p=1.048e-06 |
| **H5** | `gpu-small` | T=0.6, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.819 | 1 | 1 | -1.055 | t-test p=1 |
| **H1** | `gpu-small` | T=0.6, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.578 | 2.796e-05 | 0.0007485 | -1.609 | t-test p=2.768e-08 |
| **H5** | `gpu-small` | T=0.6, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 0.778 | 1 | 1 | -0.931 | t-test p=0.9999 |
| **H1** | `gpu-small` | T=0.6, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.452 | 1.17e-05 | 0.0007485 | -2.724 | t-test p=1.292e-12 |
| **H5** | `gpu-small` | T=0.6, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.651 | 1 | 1 | -2.027 | t-test p=1 |
| **H1** | `gpu-small` | T=0.6, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.409 | 9.027e-06 | 0.0007485 | -3.272 | t-test p=2.819e-14 |
| **H5** | `gpu-small` | T=0.6, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.474 | 1 | 1 | -2.629 | t-test p=1 |
| **H1** | `gpu-small` | T=0.8, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.653 | 1.028e-05 | 0.0007485 | -3.354 | t-test p=1.675e-14 |
| **H5** | `gpu-small` | T=0.8, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.851 | 1 | 1 | -1.093 | t-test p=1 |
| **H1** | `gpu-small` | T=0.8, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.565 | 1.026e-05 | 0.0007485 | -2.752 | t-test p=1.042e-12 |
| **H5** | `gpu-small` | T=0.8, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 0.744 | 1 | 1 | -1.673 | t-test p=1 |
| **H1** | `gpu-small` | T=0.8, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.444 | 9.081e-06 | 0.0007485 | -3.808 | t-test p=1.098e-15 |
| **H5** | `gpu-small` | T=0.8, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.647 | 1 | 1 | -2.527 | t-test p=1 |
| **H1** | `gpu-small` | T=0.8, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.439 | 1.938e-05 | 0.0007485 | -1.803 | t-test p=3.776e-09 |
| **H5** | `gpu-small` | T=0.8, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.467 | 1 | 1 | -3.069 | t-test p=1 |
| **H1** | `gpu-small` | T=1, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.662 | 9.027e-06 | 0.0007485 | -3.772 | t-test p=1.348e-15 |
| **H5** | `gpu-small` | T=1, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.852 | 1 | 1 | -0.959 | t-test p=1 |
| **H1** | `gpu-small` | T=1, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.577 | 1.33e-05 | 0.0007485 | -2.230 | t-test p=7.015e-11 |
| **H5** | `gpu-small` | T=1, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 0.730 | 1 | 1 | -1.852 | t-test p=1 |
| **H1** | `gpu-small` | T=1, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.492 | 1.788e-07 | 1.591e-05 | -2.564 | t-test p=4.423e-12 |
| **H5** | `gpu-small` | T=1, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.569 | 1 | 1 | -2.817 | t-test p=1 |
| **H1** | `gpu-small` | T=1, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.450 | 1.333e-05 | 0.0007485 | -2.311 | t-test p=3.489e-11 |
| **H5** | `gpu-small` | T=1, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.420 | 1 | 1 | -3.543 | t-test p=1 |
| **H3** | `gpu-small` | T=0, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 5.788e-09 | 3.674e-08 | 41.250 | best_K=1 |
| **H3** | `gpu-small` | T=0.6, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 5.249e-09 | 3.674e-08 | 41.450 | best_K=1 |
| **H3** | `gpu-small` | T=0.8, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 1.791e-09 | 1.97e-08 | 43.650 | best_K=1 |
| **H3** | `gpu-small` | T=1, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 4.376e-13 | 8.966e-12 | 60.600 | best_K=1 |
| **H4a** | `gpu-small` | T=0, K=1 | Kruskal-Wallis(alpha) | 20 | n/a | 0.01061 | 0.3289 | 9.092 | code=0.906, fact=0.690, story=0.736 |
| **H4a** | `gpu-small` | T=0, K=2 | Kruskal-Wallis(alpha) | 20 | n/a | 0.015 | 0.3796 | 8.399 | code=0.911, fact=0.704, story=0.722 |
| **H4a** | `gpu-small` | T=0, K=4 | Kruskal-Wallis(alpha) | 20 | n/a | 0.0146 | 0.3796 | 8.453 | code=0.913, fact=0.695, story=0.736 |
| **H4a** | `gpu-small` | T=0, K=8 | Kruskal-Wallis(alpha) | 20 | n/a | 0.01284 | 0.3724 | 8.710 | code=0.919, fact=0.694, story=0.734 |
| **H4a** | `gpu-small` | T=0.6, K=1 | Kruskal-Wallis(alpha) | 22 | n/a | 0.001853 | 0.08152 | 12.582 | code=0.905, fact=0.731, story=0.736 |
| **H4a** | `gpu-small` | T=0.6, K=2 | Kruskal-Wallis(alpha) | 22 | n/a | 0.001032 | 0.05159 | 13.753 | code=0.898, fact=0.736, story=0.743 |
| **H4a** | `gpu-small` | T=0.6, K=4 | Kruskal-Wallis(alpha) | 22 | n/a | 0.003119 | 0.1236 | 11.541 | code=0.871, fact=0.736, story=0.753 |
| **H4a** | `gpu-small` | T=0.6, K=8 | Kruskal-Wallis(alpha) | 23 | n/a | 0.0001351 | 0.01216 | 17.818 | code=0.902, fact=0.733, story=0.709 |
| **H4a** | `gpu-small` | T=0.8, K=1 | Kruskal-Wallis(alpha) | 23 | n/a | 0.009817 | 0.3141 | 9.247 | code=0.858, fact=0.731, story=0.725 |
| **H4a** | `gpu-small` | T=0.8, K=2 | Kruskal-Wallis(alpha) | 22 | n/a | 0.003488 | 0.1309 | 11.317 | code=0.869, fact=0.722, story=0.755 |
| **H4a** | `gpu-small` | T=0.8, K=4 | Kruskal-Wallis(alpha) | 23 | n/a | 0.002185 | 0.09175 | 12.253 | code=0.828, fact=0.726, story=0.734 |
| **H4a** | `gpu-small` | T=0.8, K=8 | Kruskal-Wallis(alpha) | 23 | n/a | 0.0007344 | 0.04333 | 14.433 | code=0.857, fact=0.751, story=0.717 |
| **H4a** | `gpu-small` | T=1, K=1 | Kruskal-Wallis(alpha) | 24 | n/a | 0.001357 | 0.06242 | 13.205 | code=0.822, fact=0.701, story=0.740 |
| **H4a** | `gpu-small` | T=1, K=2 | Kruskal-Wallis(alpha) | 23 | n/a | 0.0005501 | 0.03962 | 15.011 | code=0.806, fact=0.708, story=0.739 |
| **H4a** | `gpu-small` | T=1, K=4 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0158 | 0.3796 | 8.295 | code=0.760, fact=0.693, story=0.731 |
| **H4a** | `gpu-small` | T=1, K=8 | Kruskal-Wallis(alpha) | 24 | n/a | 0.05828 | 0.5828 | 5.685 | code=0.764, fact=0.692, story=0.705 |
| **H4b** | `gpu-small` | T=0 vs T=1, K=1 | Wilcoxon(alpha_0 > alpha_T) | 20 | 0.019 | 0.2979 | 1 | 0.200 | t-test p=0.1907 |
| **H4b** | `gpu-small` | T=0 vs T=1, K=2 | Wilcoxon(alpha_0 > alpha_T) | 20 | 0.018 | 0.249 | 1 | 0.234 | t-test p=0.1538 |
| **H4b** | `gpu-small` | T=0 vs T=1, K=4 | Wilcoxon(alpha_0 > alpha_T) | 20 | 0.037 | 0.07682 | 1 | 0.387 | t-test p=0.05003 |
| **H4b** | `gpu-small` | T=0 vs T=1, K=8 | Wilcoxon(alpha_0 > alpha_T) | 20 | 0.039 | 0.07682 | 1 | 0.385 | t-test p=0.05076 |
| **H1** | `cpu-small` | T=0, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.697 | 0.0004881 | 0.005758 | -0.968 | t-test p=4.401e-05 |
| **H2** | `cpu-small` | T=0, K=1 | Wilcoxon(log e2e_x != 0) | 24 | 1.224 | 0.004811 | 0.02886 | 0.766 | t-test p=0.001038 |
| **H1** | `cpu-small` | T=0, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.584 | 0.0004798 | 0.005758 | -1.165 | t-test p=4.086e-06 |
| **H2** | `cpu-small` | T=0, K=2 | Wilcoxon(log e2e_x != 0) | 24 | 1.006 | 0.3596 | 0.661 | 0.029 | t-test p=0.8868 |
| **H1** | `cpu-small` | T=0, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.497 | 0.0005026 | 0.005758 | -1.280 | t-test p=1.07e-06 |
| **H2** | `cpu-small` | T=0, K=4 | Wilcoxon(log e2e_x != 0) | 24 | 0.857 | 0.00533 | 0.02886 | -0.648 | t-test p=0.00423 |
| **H1** | `cpu-small` | T=0, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.450 | 0.000496 | 0.005758 | -1.325 | t-test p=6.325e-07 |
| **H2** | `cpu-small` | T=0, K=8 | Wilcoxon(log e2e_x != 0) | 24 | 0.669 | 4.423e-05 | 0.0003538 | -1.168 | t-test p=7.927e-06 |
| **H1** | `cpu-small` | T=0.8, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.694 | 1.701e-05 | 0.0007485 | -1.971 | t-test p=7.346e-10 |
| **H2** | `cpu-small` | T=0.8, K=1 | Wilcoxon(log e2e_x != 0) | 24 | 1.158 | 0.01378 | 0.05512 | 0.473 | t-test p=0.02965 |
| **H1** | `cpu-small` | T=0.8, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.594 | 4.002e-05 | 0.0008805 | -1.506 | t-test p=8.392e-08 |
| **H2** | `cpu-small` | T=0.8, K=2 | Wilcoxon(log e2e_x != 0) | 24 | 0.965 | 0.3305 | 0.661 | -0.121 | t-test p=0.5602 |
| **H1** | `cpu-small` | T=0.8, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.465 | 1.327e-05 | 0.0007485 | -2.503 | t-test p=7.164e-12 |
| **H2** | `cpu-small` | T=0.8, K=4 | Wilcoxon(log e2e_x != 0) | 24 | 0.862 | 0.01641 | 0.05512 | -0.510 | t-test p=0.02005 |
| **H1** | `cpu-small` | T=0.8, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.383 | 1.034e-05 | 0.0007485 | -3.507 | t-test p=6.447e-15 |
| **H2** | `cpu-small` | T=0.8, K=8 | Wilcoxon(log e2e_x != 0) | 24 | 0.738 | 0.0001755 | 0.001228 | -1.010 | t-test p=5.312e-05 |
| **H3** | `cpu-small` | T=0, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 2.61e-13 | 5.742e-12 | 61.650 | best_K=1 |
| **H3** | `cpu-small` | T=0.8, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 9.799e-05 | 0.000392 | 21.150 | best_K=1 |
| **H4a** | `cpu-small` | T=0, K=1 | Kruskal-Wallis(alpha) | 20 | n/a | 0.01061 | 0.3289 | 9.092 | code=0.906, fact=0.690, story=0.736 |
| **H4a** | `cpu-small` | T=0, K=2 | Kruskal-Wallis(alpha) | 20 | n/a | 0.015 | 0.3796 | 8.399 | code=0.911, fact=0.704, story=0.722 |
| **H4a** | `cpu-small` | T=0, K=4 | Kruskal-Wallis(alpha) | 20 | n/a | 0.0146 | 0.3796 | 8.453 | code=0.913, fact=0.695, story=0.736 |
| **H4a** | `cpu-small` | T=0, K=8 | Kruskal-Wallis(alpha) | 20 | n/a | 0.01284 | 0.3724 | 8.710 | code=0.919, fact=0.694, story=0.734 |
| **H4a** | `cpu-small` | T=0.8, K=1 | Kruskal-Wallis(alpha) | 21 | n/a | 0.00638 | 0.2169 | 10.109 | code=0.828, fact=0.716, story=0.743 |
| **H4a** | `cpu-small` | T=0.8, K=2 | Kruskal-Wallis(alpha) | 21 | n/a | 0.04491 | 0.5389 | 6.206 | code=0.817, fact=0.732, story=0.732 |
| **H4a** | `cpu-small` | T=0.8, K=4 | Kruskal-Wallis(alpha) | 22 | n/a | 0.01549 | 0.3796 | 8.336 | code=0.846, fact=0.721, story=0.736 |
| **H4a** | `cpu-small` | T=0.8, K=8 | Kruskal-Wallis(alpha) | 22 | n/a | 0.001887 | 0.08152 | 12.545 | code=0.842, fact=0.740, story=0.730 |
| **H4b** | `cpu-small` | T=0 vs T=0.8, K=1 | Wilcoxon(alpha_0 > alpha_T) | 19 | -0.005 | 0.6887 | 1 | -0.056 | t-test p=0.5945 |
| **H4b** | `cpu-small` | T=0 vs T=0.8, K=2 | Wilcoxon(alpha_0 > alpha_T) | 19 | -0.005 | 0.7673 | 1 | -0.075 | t-test p=0.6255 |
| **H4b** | `cpu-small` | T=0 vs T=0.8, K=4 | Wilcoxon(alpha_0 > alpha_T) | 20 | -0.002 | 0.6762 | 1 | -0.021 | t-test p=0.5371 |
| **H4b** | `cpu-small` | T=0 vs T=0.8, K=8 | Wilcoxon(alpha_0 > alpha_T) | 20 | 0.001 | 0.5653 | 1 | 0.010 | t-test p=0.4825 |
| **H1** | `gpu-bf16` | T=0, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.696 | 0.0004995 | 0.005758 | -0.971 | t-test p=4.271e-05 |
| **H5** | `gpu-bf16` | T=0, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.866 | 0.9931 | 1 | -0.482 | t-test p=0.9865 |
| **H1** | `gpu-bf16` | T=0, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.582 | 0.0004999 | 0.005758 | -1.169 | t-test p=3.902e-06 |
| **H5** | `gpu-bf16` | T=0, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 0.757 | 1 | 1 | -0.911 | t-test p=0.9999 |
| **H1** | `gpu-bf16` | T=0, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.499 | 0.0005048 | 0.005758 | -1.278 | t-test p=1.092e-06 |
| **H5** | `gpu-bf16` | T=0, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.609 | 1 | 1 | -1.535 | t-test p=1 |
| **H1** | `gpu-bf16` | T=0, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.445 | 0.0004973 | 0.005758 | -1.329 | t-test p=6.044e-07 |
| **H5** | `gpu-bf16` | T=0, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.463 | 1 | 1 | -1.815 | t-test p=1 |
| **H3** | `gpu-bf16` | T=0, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 8.929e-13 | 1.518e-11 | 59.150 | best_K=1 |
| **H4a** | `gpu-bf16` | T=0, K=1 | Kruskal-Wallis(alpha) | 20 | n/a | 0.01597 | 0.3796 | 8.274 | code=0.896, fact=0.708, story=0.738 |
| **H4a** | `gpu-bf16` | T=0, K=2 | Kruskal-Wallis(alpha) | 20 | n/a | 0.01543 | 0.3796 | 8.344 | code=0.902, fact=0.713, story=0.734 |
| **H4a** | `gpu-bf16` | T=0, K=4 | Kruskal-Wallis(alpha) | 20 | n/a | 0.01782 | 0.3796 | 8.055 | code=0.903, fact=0.707, story=0.728 |
| **H4a** | `gpu-bf16` | T=0, K=8 | Kruskal-Wallis(alpha) | 20 | n/a | 0.01732 | 0.3796 | 8.112 | code=0.919, fact=0.715, story=0.736 |
| **H1** | `gpu-smol135` | T=0, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.661 | 0.000229 | 0.00458 | -1.127 | t-test p=6.497e-06 |
| **H5** | `gpu-smol135` | T=0, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.593 | 1 | 1 | -2.314 | t-test p=1 |
| **H1** | `gpu-smol135` | T=0, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.544 | 0.0002313 | 0.00458 | -1.361 | t-test p=4.215e-07 |
| **H5** | `gpu-smol135` | T=0, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 0.486 | 1 | 1 | -3.476 | t-test p=1 |
| **H1** | `gpu-smol135` | T=0, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.453 | 0.0002329 | 0.00458 | -1.501 | t-test p=8.851e-08 |
| **H5** | `gpu-smol135` | T=0, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.368 | 1 | 1 | -3.378 | t-test p=1 |
| **H1** | `gpu-smol135` | T=0, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.402 | 0.0002327 | 0.00458 | -1.569 | t-test p=4.228e-08 |
| **H5** | `gpu-smol135` | T=0, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.253 | 1 | 1 | -3.024 | t-test p=1 |
| **H1** | `gpu-smol135` | T=0.8, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.643 | 9.054e-06 | 0.0007485 | -5.958 | t-test p=5.59e-20 |
| **H5** | `gpu-smol135` | T=0.8, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.602 | 1 | 1 | -3.832 | t-test p=1 |
| **H1** | `gpu-smol135` | T=0.8, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.548 | 1.031e-05 | 0.0007485 | -2.856 | t-test p=4.864e-13 |
| **H5** | `gpu-smol135` | T=0.8, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 0.502 | 1 | 1 | -3.849 | t-test p=1 |
| **H1** | `gpu-smol135` | T=0.8, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.454 | 1.348e-05 | 0.0007485 | -4.041 | t-test p=3.023e-16 |
| **H5** | `gpu-smol135` | T=0.8, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.364 | 1 | 1 | -4.831 | t-test p=1 |
| **H1** | `gpu-smol135` | T=0.8, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.419 | 1.543e-05 | 0.0007485 | -2.664 | t-test p=2.03e-12 |
| **H5** | `gpu-smol135` | T=0.8, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.261 | 1 | 1 | -4.508 | t-test p=1 |
| **H3** | `gpu-smol135` | T=0, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 7.704e-13 | 1.387e-11 | 59.450 | best_K=1 |
| **H3** | `gpu-smol135` | T=0.8, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 4.435e-14 | 1.02e-12 | 65.250 | best_K=1 |
| **H4a** | `gpu-smol135` | T=0, K=1 | Kruskal-Wallis(alpha) | 22 | n/a | 0.003016 | 0.1236 | 11.608 | code=0.885, fact=0.687, story=0.725 |
| **H4a** | `gpu-smol135` | T=0, K=2 | Kruskal-Wallis(alpha) | 22 | n/a | 0.001206 | 0.05669 | 13.440 | code=0.899, fact=0.663, story=0.689 |
| **H4a** | `gpu-smol135` | T=0, K=4 | Kruskal-Wallis(alpha) | 22 | n/a | 0.0007142 | 0.04285 | 14.489 | code=0.915, fact=0.650, story=0.701 |
| **H4a** | `gpu-smol135` | T=0, K=8 | Kruskal-Wallis(alpha) | 22 | n/a | 0.0007542 | 0.04333 | 14.380 | code=0.915, fact=0.671, story=0.693 |
| **H4a** | `gpu-smol135` | T=0.8, K=1 | Kruskal-Wallis(alpha) | 23 | n/a | 0.003446 | 0.1309 | 11.341 | code=0.754, fact=0.665, story=0.695 |
| **H4a** | `gpu-smol135` | T=0.8, K=2 | Kruskal-Wallis(alpha) | 23 | n/a | 0.0007432 | 0.04333 | 14.409 | code=0.835, fact=0.658, story=0.702 |
| **H4a** | `gpu-smol135` | T=0.8, K=4 | Kruskal-Wallis(alpha) | 23 | n/a | 0.000902 | 0.04771 | 14.022 | code=0.787, fact=0.676, story=0.668 |
| **H4a** | `gpu-smol135` | T=0.8, K=8 | Kruskal-Wallis(alpha) | 23 | n/a | 0.004451 | 0.1602 | 10.829 | code=0.809, fact=0.679, story=0.703 |
| **H4b** | `gpu-smol135` | T=0 vs T=0.8, K=1 | Wilcoxon(alpha_0 > alpha_T) | 22 | 0.062 | 0.009478 | 0.3602 | 0.569 | t-test p=0.007149 |
| **H4b** | `gpu-smol135` | T=0 vs T=0.8, K=2 | Wilcoxon(alpha_0 > alpha_T) | 22 | 0.024 | 0.09349 | 1 | 0.265 | t-test p=0.1138 |
| **H4b** | `gpu-smol135` | T=0 vs T=0.8, K=4 | Wilcoxon(alpha_0 > alpha_T) | 22 | 0.042 | 0.01954 | 0.6838 | 0.421 | t-test p=0.0307 |
| **H4b** | `gpu-smol135` | T=0 vs T=0.8, K=8 | Wilcoxon(alpha_0 > alpha_T) | 22 | 0.033 | 0.03971 | 1 | 0.362 | t-test p=0.05223 |
| **H1** | `gpu-smol360` | T=0, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.603 | 1.899e-05 | 0.0007485 | -3.127 | t-test p=7.369e-14 |
| **H5** | `gpu-smol360` | T=0, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.613 | 1 | 1 | -2.488 | t-test p=1 |
| **H1** | `gpu-smol360` | T=0, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.480 | 1.963e-05 | 0.0007485 | -3.081 | t-test p=1.003e-13 |
| **H5** | `gpu-smol360` | T=0, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 0.505 | 1 | 1 | -3.849 | t-test p=1 |
| **H1** | `gpu-smol360` | T=0, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.378 | 1.982e-05 | 0.0007485 | -3.050 | t-test p=1.242e-13 |
| **H5** | `gpu-smol360` | T=0, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.407 | 1 | 1 | -3.644 | t-test p=1 |
| **H1** | `gpu-smol360` | T=0, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.316 | 1.979e-05 | 0.0007485 | -3.021 | t-test p=1.518e-13 |
| **H5** | `gpu-smol360` | T=0, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.307 | 1 | 1 | -3.121 | t-test p=1 |
| **H1** | `gpu-smol360` | T=0.8, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.630 | 1.168e-05 | 0.0007485 | -2.902 | t-test p=3.502e-13 |
| **H5** | `gpu-smol360` | T=0.8, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.585 | 1 | 1 | -2.745 | t-test p=1 |
| **H1** | `gpu-smol360` | T=0.8, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.527 | 1.539e-05 | 0.0007485 | -2.479 | t-test p=8.664e-12 |
| **H5** | `gpu-smol360` | T=0.8, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 0.484 | 1 | 1 | -3.812 | t-test p=1 |
| **H1** | `gpu-smol360` | T=0.8, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.388 | 9.09e-06 | 0.0007485 | -4.994 | t-test p=2.865e-18 |
| **H5** | `gpu-smol360` | T=0.8, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.409 | 1 | 1 | -5.149 | t-test p=1 |
| **H1** | `gpu-smol360` | T=0.8, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.349 | 1.031e-05 | 0.0007485 | -3.573 | t-test p=4.313e-15 |
| **H5** | `gpu-smol360` | T=0.8, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.293 | 1 | 1 | -4.403 | t-test p=1 |
| **H3** | `gpu-smol360` | T=0, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 4.269e-13 | 8.966e-12 | 60.650 | best_K=1 |
| **H3** | `gpu-smol360` | T=0.8, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 1.884e-10 | 2.261e-09 | 48.250 | best_K=1 |
| **H4a** | `gpu-smol360` | T=0, K=1 | Kruskal-Wallis(alpha) | 22 | n/a | 0.000422 | 0.03333 | 15.541 | code=0.957, fact=0.734, story=0.799 |
| **H4a** | `gpu-smol360` | T=0, K=2 | Kruskal-Wallis(alpha) | 22 | n/a | 0.0005746 | 0.03962 | 14.924 | code=0.949, fact=0.695, story=0.773 |
| **H4a** | `gpu-smol360` | T=0, K=4 | Kruskal-Wallis(alpha) | 22 | n/a | 0.0006834 | 0.04182 | 14.577 | code=0.960, fact=0.707, story=0.764 |
| **H4a** | `gpu-smol360` | T=0, K=8 | Kruskal-Wallis(alpha) | 22 | n/a | 0.0006447 | 0.04126 | 14.693 | code=0.956, fact=0.722, story=0.774 |
| **H4a** | `gpu-smol360` | T=0.8, K=1 | Kruskal-Wallis(alpha) | 23 | n/a | 0.0004548 | 0.03456 | 15.391 | code=0.863, fact=0.743, story=0.770 |
| **H4a** | `gpu-smol360` | T=0.8, K=2 | Kruskal-Wallis(alpha) | 22 | n/a | 0.0006703 | 0.04182 | 14.615 | code=0.869, fact=0.723, story=0.767 |
| **H4a** | `gpu-smol360` | T=0.8, K=4 | Kruskal-Wallis(alpha) | 23 | n/a | 0.005841 | 0.2044 | 10.286 | code=0.851, fact=0.751, story=0.757 |
| **H4a** | `gpu-smol360` | T=0.8, K=8 | Kruskal-Wallis(alpha) | 23 | n/a | 0.000852 | 0.04771 | 14.136 | code=0.894, fact=0.729, story=0.742 |
| **H4b** | `gpu-smol360` | T=0 vs T=0.8, K=1 | Wilcoxon(alpha_0 > alpha_T) | 22 | 0.036 | 0.02125 | 0.7225 | 0.500 | t-test p=0.01447 |
| **H4b** | `gpu-smol360` | T=0 vs T=0.8, K=2 | Wilcoxon(alpha_0 > alpha_T) | 22 | 0.017 | 0.2217 | 1 | 0.200 | t-test p=0.1798 |
| **H4b** | `gpu-smol360` | T=0 vs T=0.8, K=4 | Wilcoxon(alpha_0 > alpha_T) | 22 | 0.020 | 0.1604 | 1 | 0.214 | t-test p=0.1637 |
| **H4b** | `gpu-smol360` | T=0 vs T=0.8, K=8 | Wilcoxon(alpha_0 > alpha_T) | 22 | 0.027 | 0.03171 | 1 | 0.369 | t-test p=0.04895 |
| **H1** | `cloud-smol135` | T=0, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.665 | 0.0002297 | 0.00458 | -1.117 | t-test p=7.267e-06 |
| **H5** | `cloud-smol135` | T=0, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.646 | 1 | 1 | -2.404 | t-test p=1 |
| **H1** | `cloud-smol135` | T=0, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.541 | 0.0002318 | 0.00458 | -1.372 | t-test p=3.726e-07 |
| **H5** | `cloud-smol135` | T=0, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 0.583 | 1 | 1 | -2.207 | t-test p=1 |
| **H1** | `cloud-smol135` | T=0, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.449 | 0.0002329 | 0.00458 | -1.517 | t-test p=7.407e-08 |
| **H5** | `cloud-smol135` | T=0, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.478 | 1 | 1 | -2.303 | t-test p=1 |
| **H1** | `cloud-smol135` | T=0, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.395 | 0.0002336 | 0.00458 | -1.584 | t-test p=3.611e-08 |
| **H5** | `cloud-smol135` | T=0, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.346 | 1 | 1 | -2.383 | t-test p=1 |
| **H1** | `cloud-smol135` | T=0.8, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.643 | 9.036e-06 | 0.0007485 | -5.888 | t-test p=7.304e-20 |
| **H5** | `cloud-smol135` | T=0.8, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.637 | 1 | 1 | -6.821 | t-test p=1 |
| **H1** | `cloud-smol135` | T=0.8, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.545 | 1.028e-05 | 0.0007485 | -2.987 | t-test p=1.926e-13 |
| **H5** | `cloud-smol135` | T=0.8, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 0.564 | 1 | 1 | -4.578 | t-test p=1 |
| **H1** | `cloud-smol135` | T=0.8, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.469 | 1.331e-05 | 0.0007485 | -3.519 | t-test p=5.986e-15 |
| **H5** | `cloud-smol135` | T=0.8, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.453 | 1 | 1 | -5.275 | t-test p=1 |
| **H1** | `cloud-smol135` | T=0.8, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.424 | 1.541e-05 | 0.0007485 | -2.612 | t-test p=3.037e-12 |
| **H5** | `cloud-smol135` | T=0.8, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.321 | 1 | 1 | -4.589 | t-test p=1 |
| **H3** | `cloud-smol135` | T=0, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 4.327e-11 | 6.058e-10 | 51.250 | best_K=1 |
| **H3** | `cloud-smol135` | T=0.8, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 4.376e-13 | 8.966e-12 | 60.600 | best_K=1 |
| **H4a** | `cloud-smol135` | T=0, K=1 | Kruskal-Wallis(alpha) | 22 | n/a | 0.001445 | 0.06504 | 13.079 | code=0.893, fact=0.672, story=0.699 |
| **H4a** | `cloud-smol135` | T=0, K=2 | Kruskal-Wallis(alpha) | 22 | n/a | 0.001049 | 0.05159 | 13.719 | code=0.894, fact=0.688, story=0.690 |
| **H4a** | `cloud-smol135` | T=0, K=4 | Kruskal-Wallis(alpha) | 22 | n/a | 0.0006638 | 0.04182 | 14.635 | code=0.915, fact=0.675, story=0.704 |
| **H4a** | `cloud-smol135` | T=0, K=8 | Kruskal-Wallis(alpha) | 22 | n/a | 0.000863 | 0.04771 | 14.110 | code=0.908, fact=0.678, story=0.705 |
| **H4a** | `cloud-smol135` | T=0.8, K=1 | Kruskal-Wallis(alpha) | 23 | n/a | 0.007177 | 0.2368 | 9.874 | code=0.748, fact=0.679, story=0.682 |
| **H4a** | `cloud-smol135` | T=0.8, K=2 | Kruskal-Wallis(alpha) | 23 | n/a | 0.0005353 | 0.03962 | 15.065 | code=0.826, fact=0.661, story=0.687 |
| **H4a** | `cloud-smol135` | T=0.8, K=4 | Kruskal-Wallis(alpha) | 23 | n/a | 0.0008731 | 0.04771 | 14.087 | code=0.791, fact=0.659, story=0.668 |
| **H4a** | `cloud-smol135` | T=0.8, K=8 | Kruskal-Wallis(alpha) | 23 | n/a | 0.02256 | 0.3796 | 7.583 | code=0.786, fact=0.672, story=0.689 |
| **H4b** | `cloud-smol135` | T=0 vs T=0.8, K=1 | Wilcoxon(alpha_0 > alpha_T) | 22 | 0.049 | 0.02935 | 0.9684 | 0.468 | t-test p=0.01981 |
| **H4b** | `cloud-smol135` | T=0 vs T=0.8, K=2 | Wilcoxon(alpha_0 > alpha_T) | 22 | 0.033 | 0.03422 | 1 | 0.434 | t-test p=0.02723 |
| **H4b** | `cloud-smol135` | T=0 vs T=0.8, K=4 | Wilcoxon(alpha_0 > alpha_T) | 22 | 0.060 | 0.001252 | 0.0501 | 0.790 | t-test p=0.0006557 |
| **H4b** | `cloud-smol135` | T=0 vs T=0.8, K=8 | Wilcoxon(alpha_0 > alpha_T) | 22 | 0.049 | 0.01043 | 0.3859 | 0.519 | t-test p=0.01202 |
| **H1** | `cloud-q06` | T=0, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.593 | 8.566e-06 | 0.0007485 | -8.917 | t-test p=6.168e-24 |
| **H5** | `cloud-q06` | T=0, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.859 | 1 | 1 | -1.944 | t-test p=1 |
| **H1** | `cloud-q06` | T=0, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.462 | 8.992e-06 | 0.0007485 | -8.345 | t-test p=2.784e-23 |
| **H5** | `cloud-q06` | T=0, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 0.830 | 1 | 1 | -1.346 | t-test p=1 |
| **H1** | `cloud-q06` | T=0, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.364 | 8.895e-06 | 0.0007485 | -7.222 | t-test p=7.348e-22 |
| **H5** | `cloud-q06` | T=0, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.728 | 1 | 1 | -1.190 | t-test p=1 |
| **H1** | `cloud-q06` | T=0, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.303 | 9.036e-06 | 0.0007485 | -6.103 | t-test p=3.261e-20 |
| **H5** | `cloud-q06` | T=0, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.567 | 1 | 1 | -1.236 | t-test p=1 |
| **H1** | `cloud-q06` | T=0.8, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.591 | 9.099e-06 | 0.0007485 | -13.653 | t-test p=3.698e-28 |
| **H5** | `cloud-q06` | T=0.8, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.852 | 1 | 1 | -3.132 | t-test p=1 |
| **H1** | `cloud-q06` | T=0.8, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.452 | 9.09e-06 | 0.0007485 | -13.601 | t-test p=4.034e-28 |
| **H5** | `cloud-q06` | T=0.8, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 0.836 | 1 | 1 | -1.913 | t-test p=1 |
| **H1** | `cloud-q06` | T=0.8, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.349 | 5.96e-08 | 5.484e-06 | -11.256 | t-test p=3.051e-26 |
| **H5** | `cloud-q06` | T=0.8, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.742 | 1 | 1 | -1.607 | t-test p=1 |
| **H1** | `cloud-q06` | T=0.8, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.297 | 5.96e-08 | 5.484e-06 | -10.123 | t-test p=3.434e-25 |
| **H5** | `cloud-q06` | T=0.8, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.555 | 1 | 1 | -2.098 | t-test p=1 |
| **H3** | `cloud-q06` | T=0, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 0.0003079 | 0.0008809 | 18.750 | best_K=1 |
| **H3** | `cloud-q06` | T=0.8, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 5.53e-11 | 7.189e-10 | 50.750 | best_K=1 |
| **H4a** | `cloud-q06` | T=0, K=1 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0005587 | 0.03962 | 14.980 | code=0.951, fact=0.706, story=0.685 |
| **H4a** | `cloud-q06` | T=0, K=2 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0009534 | 0.04862 | 13.911 | code=0.933, fact=0.725, story=0.689 |
| **H4a** | `cloud-q06` | T=0, K=4 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0005417 | 0.03962 | 15.042 | code=0.942, fact=0.670, story=0.696 |
| **H4a** | `cloud-q06` | T=0, K=8 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0005791 | 0.03962 | 14.908 | code=0.946, fact=0.674, story=0.699 |
| **H4a** | `cloud-q06` | T=0.8, K=1 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0001225 | 0.01115 | 18.015 | code=0.903, fact=0.767, story=0.675 |
| **H4a** | `cloud-q06` | T=0.8, K=2 | Kruskal-Wallis(alpha) | 24 | n/a | 0.000445 | 0.03439 | 15.435 | code=0.899, fact=0.739, story=0.708 |
| **H4a** | `cloud-q06` | T=0.8, K=4 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0003598 | 0.0295 | 15.860 | code=0.900, fact=0.761, story=0.687 |
| **H4a** | `cloud-q06` | T=0.8, K=8 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0001975 | 0.01718 | 17.060 | code=0.877, fact=0.760, story=0.684 |
| **H4b** | `cloud-q06` | T=0 vs T=0.8, K=1 | Wilcoxon(alpha_0 > alpha_T) | 24 | -0.001 | 0.4944 | 1 | -0.011 | t-test p=0.5214 |
| **H4b** | `cloud-q06` | T=0 vs T=0.8, K=2 | Wilcoxon(alpha_0 > alpha_T) | 24 | 0.001 | 0.3735 | 1 | 0.006 | t-test p=0.4882 |
| **H4b** | `cloud-q06` | T=0 vs T=0.8, K=4 | Wilcoxon(alpha_0 > alpha_T) | 24 | -0.013 | 0.3524 | 1 | -0.116 | t-test p=0.7117 |
| **H4b** | `cloud-q06` | T=0 vs T=0.8, K=8 | Wilcoxon(alpha_0 > alpha_T) | 24 | -0.001 | 0.2544 | 1 | -0.005 | t-test p=0.5088 |
| **H1** | `cloud-q17` | T=0, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.577 | 8.956e-06 | 0.0007485 | -9.999 | t-test p=4.553e-25 |
| **H5** | `cloud-q17` | T=0, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.882 | 1 | 1 | -1.257 | t-test p=1 |
| **H1** | `cloud-q17` | T=0, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.444 | 8.939e-06 | 0.0007485 | -10.242 | t-test p=2.634e-25 |
| **H5** | `cloud-q17` | T=0, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 0.856 | 1 | 1 | -1.147 | t-test p=1 |
| **H1** | `cloud-q17` | T=0, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.331 | 8.886e-06 | 0.0007485 | -9.820 | t-test p=6.873e-25 |
| **H5** | `cloud-q17` | T=0, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.790 | 0.9997 | 1 | -0.957 | t-test p=0.9999 |
| **H1** | `cloud-q17` | T=0, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.264 | 9.045e-06 | 0.0007485 | -9.057 | t-test p=4.33e-24 |
| **H5** | `cloud-q17` | T=0, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.630 | 1 | 1 | -1.129 | t-test p=1 |
| **H1** | `cloud-q17` | T=0.8, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.577 | 9.09e-06 | 0.0007485 | -16.668 | t-test p=3.825e-30 |
| **H5** | `cloud-q17` | T=0.8, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.872 | 1 | 1 | -2.876 | t-test p=1 |
| **H1** | `cloud-q17` | T=0.8, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.434 | 9.09e-06 | 0.0007485 | -17.312 | t-test p=1.606e-30 |
| **H5** | `cloud-q17` | T=0.8, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 0.861 | 1 | 1 | -2.014 | t-test p=1 |
| **H1** | `cloud-q17` | T=0.8, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.320 | 9.054e-06 | 0.0007485 | -13.776 | t-test p=3.009e-28 |
| **H5** | `cloud-q17` | T=0.8, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.792 | 1 | 1 | -1.527 | t-test p=1 |
| **H1** | `cloud-q17` | T=0.8, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.257 | 5.96e-08 | 5.484e-06 | -13.433 | t-test p=5.367e-28 |
| **H5** | `cloud-q17` | T=0.8, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.623 | 1 | 1 | -1.954 | t-test p=1 |
| **H3** | `cloud-q17` | T=0, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 0.007214 | 0.007214 | 12.050 | best_K=1 |
| **H3** | `cloud-q17` | T=0.8, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 2.92e-09 | 2.628e-08 | 42.650 | best_K=1 |
| **H4a** | `cloud-q17` | T=0, K=1 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0005772 | 0.03962 | 14.915 | code=0.982, fact=0.744, story=0.749 |
| **H4a** | `cloud-q17` | T=0, K=2 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0005436 | 0.03962 | 15.035 | code=0.969, fact=0.765, story=0.720 |
| **H4a** | `cloud-q17` | T=0, K=4 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0005568 | 0.03962 | 14.987 | code=0.981, fact=0.744, story=0.742 |
| **H4a** | `cloud-q17` | T=0, K=8 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0004559 | 0.03456 | 15.387 | code=0.973, fact=0.748, story=0.738 |
| **H4a** | `cloud-q17` | T=0.8, K=1 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0005685 | 0.03962 | 14.945 | code=0.947, fact=0.787, story=0.767 |
| **H4a** | `cloud-q17` | T=0.8, K=2 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0001534 | 0.01365 | 17.565 | code=0.918, fact=0.797, story=0.747 |
| **H4a** | `cloud-q17` | T=0.8, K=4 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0003005 | 0.02494 | 16.220 | code=0.931, fact=0.798, story=0.753 |
| **H4a** | `cloud-q17` | T=0.8, K=8 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0002055 | 0.01767 | 16.980 | code=0.922, fact=0.795, story=0.755 |
| **H4b** | `cloud-q17` | T=0 vs T=0.8, K=1 | Wilcoxon(alpha_0 > alpha_T) | 24 | -0.009 | 0.6784 | 1 | -0.129 | t-test p=0.7336 |
| **H4b** | `cloud-q17` | T=0 vs T=0.8, K=2 | Wilcoxon(alpha_0 > alpha_T) | 24 | -0.003 | 0.4609 | 1 | -0.034 | t-test p=0.5654 |
| **H4b** | `cloud-q17` | T=0 vs T=0.8, K=4 | Wilcoxon(alpha_0 > alpha_T) | 24 | -0.005 | 0.4387 | 1 | -0.053 | t-test p=0.602 |
| **H4b** | `cloud-q17` | T=0 vs T=0.8, K=8 | Wilcoxon(alpha_0 > alpha_T) | 24 | -0.005 | 0.5279 | 1 | -0.058 | t-test p=0.61 |
| **H1** | `cloud-gpt2` | T=0, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.614 | 8.738e-06 | 0.0007485 | -11.352 | t-test p=2.515e-26 |
| **H5** | `cloud-gpt2` | T=0, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 1.080 | 3.278e-06 | 0.0002459 | 1.453 | t-test p=1.501e-07 |
| **H1** | `cloud-gpt2` | T=0, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.480 | 8.816e-06 | 0.0007485 | -10.993 | t-test p=5.243e-26 |
| **H5** | `cloud-gpt2` | T=0, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 1.196 | 2.98e-07 | 2.295e-05 | 1.823 | t-test p=3.082e-09 |
| **H1** | `cloud-gpt2` | T=0, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.395 | 8.506e-06 | 0.0007485 | -11.057 | t-test p=4.591e-26 |
| **H5** | `cloud-gpt2` | T=0, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 1.151 | 4.542e-05 | 0.00327 | 1.004 | t-test p=2.857e-05 |
| **H1** | `cloud-gpt2` | T=0, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.346 | 8.842e-06 | 0.0007485 | -9.261 | t-test p=2.61e-24 |
| **H5** | `cloud-gpt2` | T=0, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.928 | 0.9772 | 1 | -0.342 | t-test p=0.9464 |
| **H1** | `cloud-gpt2` | T=0.8, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.624 | 9.001e-06 | 0.0007485 | -15.109 | t-test p=3.635e-29 |
| **H5** | `cloud-gpt2` | T=0.8, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 1.054 | 4.172e-07 | 3.171e-05 | 1.604 | t-test p=2.906e-08 |
| **H1** | `cloud-gpt2` | T=0.8, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.491 | 8.956e-06 | 0.0007485 | -18.417 | t-test p=3.884e-31 |
| **H5** | `cloud-gpt2` | T=0.8, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 1.150 | 1.192e-07 | 9.298e-06 | 2.541 | t-test p=5.295e-12 |
| **H1** | `cloud-gpt2` | T=0.8, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.411 | 8.965e-06 | 0.0007485 | -20.347 | t-test p=3.948e-32 |
| **H5** | `cloud-gpt2` | T=0.8, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 1.075 | 3.195e-05 | 0.002332 | 1.039 | t-test p=1.87e-05 |
| **H1** | `cloud-gpt2` | T=0.8, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.378 | 9.036e-06 | 0.0007485 | -8.161 | t-test p=4.614e-23 |
| **H5** | `cloud-gpt2` | T=0.8, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.854 | 1 | 1 | -1.206 | t-test p=1 |
| **H3** | `cloud-gpt2` | T=0, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 2.000 | 2.074e-09 | 2.074e-08 | 43.350 | best_K=2 |
| **H3** | `cloud-gpt2` | T=0.8, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 2.000 | 2.995e-11 | 4.493e-10 | 52.000 | best_K=2 |
| **H4a** | `cloud-gpt2` | T=0, K=1 | Kruskal-Wallis(alpha) | 24 | n/a | 0.02739 | 0.3796 | 7.195 | code=0.684, fact=0.622, story=0.764 |
| **H4a** | `cloud-gpt2` | T=0, K=2 | Kruskal-Wallis(alpha) | 24 | n/a | 0.06544 | 0.5889 | 5.453 | code=0.736, fact=0.639, story=0.740 |
| **H4a** | `cloud-gpt2` | T=0, K=4 | Kruskal-Wallis(alpha) | 24 | n/a | 0.04623 | 0.5389 | 6.148 | code=0.721, fact=0.637, story=0.722 |
| **H4a** | `cloud-gpt2` | T=0, K=8 | Kruskal-Wallis(alpha) | 24 | n/a | 0.01772 | 0.3796 | 8.066 | code=0.734, fact=0.632, story=0.731 |
| **H4a** | `cloud-gpt2` | T=0.8, K=1 | Kruskal-Wallis(alpha) | 24 | n/a | 0.4677 | 1 | 1.520 | code=0.649, fact=0.671, story=0.689 |
| **H4a** | `cloud-gpt2` | T=0.8, K=2 | Kruskal-Wallis(alpha) | 24 | n/a | 0.4035 | 1 | 1.815 | code=0.676, fact=0.663, story=0.699 |
| **H4a** | `cloud-gpt2` | T=0.8, K=4 | Kruskal-Wallis(alpha) | 24 | n/a | 0.4025 | 1 | 1.820 | code=0.667, fact=0.653, story=0.670 |
| **H4a** | `cloud-gpt2` | T=0.8, K=8 | Kruskal-Wallis(alpha) | 24 | n/a | 0.3439 | 1 | 2.135 | code=0.683, fact=0.654, story=0.680 |
| **H4b** | `cloud-gpt2` | T=0 vs T=0.8, K=1 | Wilcoxon(alpha_0 > alpha_T) | 24 | 0.020 | 0.3017 | 1 | 0.215 | t-test p=0.1511 |
| **H4b** | `cloud-gpt2` | T=0 vs T=0.8, K=2 | Wilcoxon(alpha_0 > alpha_T) | 24 | 0.025 | 0.04469 | 1 | 0.325 | t-test p=0.06269 |
| **H4b** | `cloud-gpt2` | T=0 vs T=0.8, K=4 | Wilcoxon(alpha_0 > alpha_T) | 24 | 0.030 | 0.007522 | 0.2934 | 0.405 | t-test p=0.02967 |
| **H4b** | `cloud-gpt2` | T=0 vs T=0.8, K=8 | Wilcoxon(alpha_0 > alpha_T) | 24 | 0.027 | 0.01457 | 0.5244 | 0.353 | t-test p=0.0485 |
| **H1** | `cloud-gpt2m` | T=0, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.585 | 8.523e-06 | 0.0007485 | -14.451 | t-test p=1.008e-28 |
| **H5** | `cloud-gpt2m` | T=0, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.969 | 0.9964 | 1 | -0.611 | t-test p=0.9968 |
| **H1** | `cloud-gpt2m` | T=0, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.441 | 8.625e-06 | 0.0007485 | -15.672 | t-test p=1.571e-29 |
| **H5** | `cloud-gpt2m` | T=0, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 1.018 | 0.09375 | 1 | 0.227 | t-test p=0.1388 |
| **H1** | `cloud-gpt2m` | T=0, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.339 | 8.694e-06 | 0.0007485 | -14.601 | t-test p=7.95e-29 |
| **H5** | `cloud-gpt2m` | T=0, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.948 | 0.9677 | 1 | -0.379 | t-test p=0.9618 |
| **H1** | `cloud-gpt2m` | T=0, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.281 | 8.816e-06 | 0.0007485 | -12.174 | t-test p=5.089e-27 |
| **H5** | `cloud-gpt2m` | T=0, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.760 | 1 | 1 | -1.126 | t-test p=1 |
| **H1** | `cloud-gpt2m` | T=0.8, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.598 | 8.974e-06 | 0.0007485 | -18.415 | t-test p=3.893e-31 |
| **H5** | `cloud-gpt2m` | T=0.8, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.941 | 1 | 1 | -1.974 | t-test p=1 |
| **H1** | `cloud-gpt2m` | T=0.8, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.452 | 9.063e-06 | 0.0007485 | -24.712 | t-test p=4.552e-34 |
| **H5** | `cloud-gpt2m` | T=0.8, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 0.985 | 0.9322 | 1 | -0.292 | t-test p=0.917 |
| **H1** | `cloud-gpt2m` | T=0.8, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.353 | 9.027e-06 | 0.0007485 | -27.995 | t-test p=2.594e-35 |
| **H5** | `cloud-gpt2m` | T=0.8, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.907 | 1 | 1 | -1.628 | t-test p=1 |
| **H1** | `cloud-gpt2m` | T=0.8, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.291 | 9.063e-06 | 0.0007485 | -27.896 | t-test p=2.814e-35 |
| **H5** | `cloud-gpt2m` | T=0.8, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.716 | 1 | 1 | -3.382 | t-test p=1 |
| **H3** | `cloud-gpt2m` | T=0, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 2.000 | 3.142e-09 | 2.628e-08 | 42.500 | best_K=2 |
| **H3** | `cloud-gpt2m` | T=0.8, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 2.000 | 5.925e-12 | 9.48e-11 | 55.300 | best_K=2 |
| **H4a** | `cloud-gpt2m` | T=0, K=1 | Kruskal-Wallis(alpha) | 24 | n/a | 0.016 | 0.3796 | 8.271 | code=0.823, fact=0.708, story=0.801 |
| **H4a** | `cloud-gpt2m` | T=0, K=2 | Kruskal-Wallis(alpha) | 24 | n/a | 0.01335 | 0.3724 | 8.633 | code=0.841, fact=0.729, story=0.800 |
| **H4a** | `cloud-gpt2m` | T=0, K=4 | Kruskal-Wallis(alpha) | 24 | n/a | 0.00306 | 0.1236 | 11.579 | code=0.846, fact=0.710, story=0.783 |
| **H4a** | `cloud-gpt2m` | T=0, K=8 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0008891 | 0.04771 | 14.051 | code=0.854, fact=0.707, story=0.786 |
| **H4a** | `cloud-gpt2m` | T=0.8, K=1 | Kruskal-Wallis(alpha) | 24 | n/a | 0.4242 | 1 | 1.715 | code=0.738, fact=0.730, story=0.766 |
| **H4a** | `cloud-gpt2m` | T=0.8, K=2 | Kruskal-Wallis(alpha) | 24 | n/a | 0.968 | 1 | 0.065 | code=0.757, fact=0.760, story=0.754 |
| **H4a** | `cloud-gpt2m` | T=0.8, K=4 | Kruskal-Wallis(alpha) | 24 | n/a | 0.1252 | 1 | 4.155 | code=0.751, fact=0.736, story=0.770 |
| **H4a** | `cloud-gpt2m` | T=0.8, K=8 | Kruskal-Wallis(alpha) | 24 | n/a | 0.1777 | 1 | 3.455 | code=0.771, fact=0.745, story=0.768 |
| **H4b** | `cloud-gpt2m` | T=0 vs T=0.8, K=1 | Wilcoxon(alpha_0 > alpha_T) | 24 | 0.033 | 0.03936 | 1 | 0.401 | t-test p=0.03077 |
| **H4b** | `cloud-gpt2m` | T=0 vs T=0.8, K=2 | Wilcoxon(alpha_0 > alpha_T) | 24 | 0.033 | 0.06042 | 1 | 0.386 | t-test p=0.03556 |
| **H4b** | `cloud-gpt2m` | T=0 vs T=0.8, K=4 | Wilcoxon(alpha_0 > alpha_T) | 24 | 0.027 | 0.07575 | 1 | 0.337 | t-test p=0.05602 |
| **H4b** | `cloud-gpt2m` | T=0 vs T=0.8, K=8 | Wilcoxon(alpha_0 > alpha_T) | 24 | 0.021 | 0.1653 | 1 | 0.286 | t-test p=0.0873 |
| **H1** | `cloud-q06-compiled` | T=0, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.600 | 8.764e-06 | 0.0007485 | -8.331 | t-test p=2.891e-23 |
| **H5** | `cloud-q06-compiled` | T=0, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 1.256 | 5.96e-08 | 5.007e-06 | 2.913 | t-test p=3.225e-13 |
| **H1** | `cloud-q06-compiled` | T=0, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.459 | 8.877e-06 | 0.0007485 | -8.605 | t-test p=1.385e-23 |
| **H5** | `cloud-q06-compiled` | T=0, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 1.426 | 5.96e-08 | 5.007e-06 | 2.773 | t-test p=8.938e-13 |
| **H1** | `cloud-q06-compiled` | T=0, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.356 | 9.045e-06 | 0.0007485 | -7.673 | t-test p=1.87e-22 |
| **H5** | `cloud-q06-compiled` | T=0, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 1.473 | 5.96e-08 | 5.007e-06 | 1.708 | t-test p=9.842e-09 |
| **H1** | `cloud-q06-compiled` | T=0, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.292 | 9.001e-06 | 0.0007485 | -7.135 | t-test p=9.655e-22 |
| **H5** | `cloud-q06-compiled` | T=0, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 1.362 | 0.0005463 | 0.03879 | 0.822 | t-test p=0.0002637 |
| **H1** | `cloud-q06-compiled` | T=0.8, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.594 | 9.09e-06 | 0.0007485 | -13.251 | t-test p=7.332e-28 |
| **H5** | `cloud-q06-compiled` | T=0.8, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 1.250 | 5.96e-08 | 5.007e-06 | 4.826 | t-test p=6.11e-18 |
| **H1** | `cloud-q06-compiled` | T=0.8, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.450 | 9.09e-06 | 0.0007485 | -12.319 | t-test p=3.882e-27 |
| **H5** | `cloud-q06-compiled` | T=0.8, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 1.426 | 5.96e-08 | 5.007e-06 | 3.983 | t-test p=4.134e-16 |
| **H1** | `cloud-q06-compiled` | T=0.8, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.352 | 9.099e-06 | 0.0007485 | -10.113 | t-test p=3.514e-25 |
| **H5** | `cloud-q06-compiled` | T=0.8, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 1.450 | 5.96e-08 | 5.007e-06 | 2.107 | t-test p=2.102e-10 |
| **H1** | `cloud-q06-compiled` | T=0.8, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.294 | 9.099e-06 | 0.0007485 | -10.154 | t-test p=3.206e-25 |
| **H5** | `cloud-q06-compiled` | T=0.8, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 1.308 | 5.245e-06 | 0.0003881 | 1.042 | t-test p=1.809e-05 |
| **H3** | `cloud-q06-compiled` | T=0, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 4.000 | 0.0002936 | 0.0008809 | 18.850 | best_K=4 |
| **H3** | `cloud-q06-compiled` | T=0.8, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 4.000 | 7.141e-06 | 3.57e-05 | 26.600 | best_K=4 |
| **H4a** | `cloud-q06-compiled` | T=0, K=1 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0003988 | 0.0319 | 15.654 | code=0.972, fact=0.666, story=0.698 |
| **H4a** | `cloud-q06-compiled` | T=0, K=2 | Kruskal-Wallis(alpha) | 24 | n/a | 0.00116 | 0.05567 | 13.519 | code=0.930, fact=0.707, story=0.713 |
| **H4a** | `cloud-q06-compiled` | T=0, K=4 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0003923 | 0.03178 | 15.687 | code=0.928, fact=0.669, story=0.709 |
| **H4a** | `cloud-q06-compiled` | T=0, K=8 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0004409 | 0.03439 | 15.453 | code=0.932, fact=0.699, story=0.704 |
| **H4a** | `cloud-q06-compiled` | T=0.8, K=1 | Kruskal-Wallis(alpha) | 24 | n/a | 0.000221 | 0.01856 | 16.835 | code=0.903, fact=0.739, story=0.675 |
| **H4a** | `cloud-q06-compiled` | T=0.8, K=2 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0002161 | 0.01836 | 16.880 | code=0.894, fact=0.769, story=0.679 |
| **H4a** | `cloud-q06-compiled` | T=0.8, K=4 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0001095 | 0.01007 | 18.240 | code=0.907, fact=0.761, story=0.672 |
| **H4a** | `cloud-q06-compiled` | T=0.8, K=8 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0001921 | 0.0169 | 17.115 | code=0.883, fact=0.767, story=0.679 |
| **H4b** | `cloud-q06-compiled` | T=0 vs T=0.8, K=1 | Wilcoxon(alpha_0 > alpha_T) | 24 | 0.007 | 0.2715 | 1 | 0.060 | t-test p=0.3849 |
| **H4b** | `cloud-q06-compiled` | T=0 vs T=0.8, K=2 | Wilcoxon(alpha_0 > alpha_T) | 24 | 0.003 | 0.1874 | 1 | 0.024 | t-test p=0.4528 |
| **H4b** | `cloud-q06-compiled` | T=0 vs T=0.8, K=4 | Wilcoxon(alpha_0 > alpha_T) | 24 | -0.011 | 0.5279 | 1 | -0.101 | t-test p=0.6869 |
| **H4b** | `cloud-q06-compiled` | T=0 vs T=0.8, K=8 | Wilcoxon(alpha_0 > alpha_T) | 24 | 0.002 | 0.3949 | 1 | 0.020 | t-test p=0.4619 |
| **H6** | `pooled` | config_means | Spearman(calibrated_x, decode_x) | 92 | 0.991 | 1.087e-81 | 1.087e-81 | 0.957 | break_even_acc=95.7%, MAE=0.043 |
| **H6** | `pooled` | all_prompts | Spearman(calibrated_x, decode_x) | 2100 | 0.974 | <1e-300 | <1e-300 | 0.922 | break_even_acc=92.2%, MAE=0.062 |

## 4. 贪心输出一致子集

只保留每次重复的词元 ID 和停止原因都与基线相同的提示词。该子集仅用于敏感性分析。

| 目录 | K | 匹配提示数 / 总数 | 全体加速比 | 匹配子集加速比 |
| --- | ---: | ---: | ---: | ---: |
| gpu-small | 1 | 24 / 24 | 0.800× | 0.800× |
| gpu-small | 2 | 24 / 24 | 0.737× | 0.737× |
| gpu-small | 4 | 24 / 24 | 0.587× | 0.587× |
| gpu-small | 8 | 24 / 24 | 0.456× | 0.456× |
| cpu-small | 1 | 24 / 24 | 1.224× | 1.224× |
| cpu-small | 2 | 24 / 24 | 1.006× | 1.006× |
| cpu-small | 4 | 24 / 24 | 0.857× | 0.857× |
| cpu-small | 8 | 24 / 24 | 0.669× | 0.669× |
| gpu-bf16 | 1 | 14 / 24 | 0.866× | 0.783× |
| gpu-bf16 | 2 | 15 / 24 | 0.757× | 0.723× |
| gpu-bf16 | 4 | 15 / 24 | 0.609× | 0.588× |
| gpu-bf16 | 8 | 16 / 24 | 0.463× | 0.463× |
| gpu-smol135 | 1 | 17 / 24 | 0.593× | 0.598× |
| gpu-smol135 | 2 | 19 / 24 | 0.486× | 0.494× |
| gpu-smol135 | 4 | 18 / 24 | 0.368× | 0.387× |
| gpu-smol135 | 8 | 19 / 24 | 0.253× | 0.274× |
| gpu-smol360 | 1 | 18 / 24 | 0.613× | 0.616× |
| gpu-smol360 | 2 | 19 / 24 | 0.505× | 0.515× |
| gpu-smol360 | 4 | 18 / 24 | 0.407× | 0.430× |
| gpu-smol360 | 8 | 19 / 24 | 0.307× | 0.336× |
| cloud-smol135 | 1 | 17 / 24 | 0.646× | 0.640× |
| cloud-smol135 | 2 | 19 / 24 | 0.583× | 0.581× |
| cloud-smol135 | 4 | 18 / 24 | 0.478× | 0.488× |
| cloud-smol135 | 8 | 16 / 24 | 0.346× | 0.364× |
| cloud-q06 | 1 | 14 / 24 | 0.859× | 0.878× |
| cloud-q06 | 2 | 15 / 24 | 0.830× | 0.882× |
| cloud-q06 | 4 | 11 / 24 | 0.728× | 0.845× |
| cloud-q06 | 8 | 13 / 24 | 0.567× | 0.734× |
| cloud-q17 | 1 | 15 / 24 | 0.882× | 0.897× |
| cloud-q17 | 2 | 15 / 24 | 0.856× | 0.899× |
| cloud-q17 | 4 | 12 / 24 | 0.790× | 0.906× |
| cloud-q17 | 8 | 13 / 24 | 0.630× | 0.775× |
| cloud-gpt2 | 1 | 15 / 24 | 1.080× | 1.081× |
| cloud-gpt2 | 2 | 13 / 24 | 1.196× | 1.189× |
| cloud-gpt2 | 4 | 13 / 24 | 1.151× | 1.184× |
| cloud-gpt2 | 8 | 13 / 24 | 0.928× | 0.963× |
| cloud-gpt2m | 1 | 16 / 24 | 0.969× | 0.976× |
| cloud-gpt2m | 2 | 13 / 24 | 1.018× | 1.038× |
| cloud-gpt2m | 4 | 13 / 24 | 0.948× | 0.983× |
| cloud-gpt2m | 8 | 13 / 24 | 0.760× | 0.815× |
| cloud-q06-compiled | 1 | 14 / 24 | 1.256× | 1.278× |
| cloud-q06-compiled | 2 | 18 / 24 | 1.426× | 1.462× |
| cloud-q06-compiled | 4 | 17 / 24 | 1.473× | 1.522× |
| cloud-q06-compiled | 8 | 18 / 24 | 1.362× | 1.483× |
