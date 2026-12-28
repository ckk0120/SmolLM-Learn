# 实验统计检验与诊断汇总

## 1. 纳入分析的实验目录

| 目录 | 配置说明 | 选用微基准长度 | c | v(2) | v(3) | v(5) | v(9) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cloud-q06` | Qwen3 0.6B->8B (RTX 5090, BF16) | 64 | 0.753 | 1.18 | 1.18 | 1.18 | 1.18 |
| `cloud-q06-long` | Qwen3 0.6B->8B (RTX 5090, BF16, 128tok) | 64 | 0.751 | 1.18 | 1.18 | 1.18 | 1.18 |
| `cloud-q17` | Qwen3 1.7B->8B (RTX 5090, BF16) | 64 | 0.778 | 1.19 | 1.19 | 1.19 | 1.19 |
| `cloud-q17-long` | Qwen3 1.7B->8B (RTX 5090, BF16, 128tok) | 64 | 0.769 | 1.18 | 1.18 | 1.17 | 1.18 |

## 2. GPU 频率与温度稳定性核查

| 目录 | 采样数 | P-State 分布 | P8 次数 | SM 中位(MHz) | SM IQR | 前后半程频漂(%) | 最高温度(°C) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `cloud-q06` | 384 | P1:384 | 0 | 2895 | 8 | +0.0 | 56 |
| `cloud-q06-long` | 384 | P1:384 | 0 | 2895 | 8 | +0.0 | 56 |
| `cloud-q17` | 384 | P1:384 | 0 | 2880 | 7 | -0.2 | 57 |
| `cloud-q17-long` | 384 | P1:384 | 0 | 2880 | 15 | -0.2 | 60 |

## 3. 假设检验结果（H1–H6，含 Holm-Bonferroni 校正）

H1–H5 的样本单位为提示词。H6 复用相同提示词和模型，其相关系数和分类准确率用于样本内描述，名义 p 值未校正观测间依赖。

| 假设 | 目录 | 条件 | 检验方法 | N | 估计值 | 原始 p | Holm p | 效应量 | 备注 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **H1** | `cloud-q06` | T=0, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.593 | 8.566e-06 | 0.0002227 | -8.917 | t-test p=6.168e-24 |
| **H5** | `cloud-q06` | T=0, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.859 | 1 | 1 | -1.944 | t-test p=1 |
| **H1** | `cloud-q06` | T=0, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.462 | 8.992e-06 | 0.0002227 | -8.345 | t-test p=2.784e-23 |
| **H5** | `cloud-q06` | T=0, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 0.830 | 1 | 1 | -1.346 | t-test p=1 |
| **H1** | `cloud-q06` | T=0, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.364 | 8.895e-06 | 0.0002227 | -7.222 | t-test p=7.348e-22 |
| **H5** | `cloud-q06` | T=0, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.728 | 1 | 1 | -1.190 | t-test p=1 |
| **H1** | `cloud-q06` | T=0, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.303 | 9.036e-06 | 0.0002227 | -6.103 | t-test p=3.261e-20 |
| **H5** | `cloud-q06` | T=0, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.567 | 1 | 1 | -1.236 | t-test p=1 |
| **H1** | `cloud-q06` | T=0.8, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.591 | 9.099e-06 | 0.0002227 | -13.653 | t-test p=3.698e-28 |
| **H5** | `cloud-q06` | T=0.8, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.852 | 1 | 1 | -3.132 | t-test p=1 |
| **H1** | `cloud-q06` | T=0.8, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.452 | 9.09e-06 | 0.0002227 | -13.601 | t-test p=4.034e-28 |
| **H5** | `cloud-q06` | T=0.8, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 0.836 | 1 | 1 | -1.913 | t-test p=1 |
| **H1** | `cloud-q06` | T=0.8, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.349 | 5.96e-08 | 1.907e-06 | -11.256 | t-test p=3.051e-26 |
| **H5** | `cloud-q06` | T=0.8, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.742 | 1 | 1 | -1.607 | t-test p=1 |
| **H1** | `cloud-q06` | T=0.8, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.297 | 5.96e-08 | 1.907e-06 | -10.123 | t-test p=3.434e-25 |
| **H5** | `cloud-q06` | T=0.8, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.555 | 1 | 1 | -2.098 | t-test p=1 |
| **H3** | `cloud-q06` | T=0, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 0.0003079 | 0.001068 | 18.750 | best_K=1 |
| **H3** | `cloud-q06` | T=0.8, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 5.53e-11 | 4.424e-10 | 50.750 | best_K=1 |
| **H4a** | `cloud-q06` | T=0, K=1 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0005587 | 0.008009 | 14.980 | code=0.951, fact=0.706, story=0.685 |
| **H4a** | `cloud-q06` | T=0, K=2 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0009534 | 0.008009 | 13.911 | code=0.933, fact=0.725, story=0.689 |
| **H4a** | `cloud-q06` | T=0, K=4 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0005417 | 0.008009 | 15.042 | code=0.942, fact=0.670, story=0.696 |
| **H4a** | `cloud-q06` | T=0, K=8 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0005791 | 0.008009 | 14.908 | code=0.946, fact=0.674, story=0.699 |
| **H4a** | `cloud-q06` | T=0.8, K=1 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0001225 | 0.003675 | 18.015 | code=0.903, fact=0.767, story=0.675 |
| **H4a** | `cloud-q06` | T=0.8, K=2 | Kruskal-Wallis(alpha) | 24 | n/a | 0.000445 | 0.008009 | 15.435 | code=0.899, fact=0.739, story=0.708 |
| **H4a** | `cloud-q06` | T=0.8, K=4 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0003598 | 0.007915 | 15.860 | code=0.900, fact=0.761, story=0.687 |
| **H4a** | `cloud-q06` | T=0.8, K=8 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0001975 | 0.005134 | 17.060 | code=0.877, fact=0.760, story=0.684 |
| **H4b** | `cloud-q06` | T=0 vs T=0.8, K=1 | Wilcoxon(alpha_0 > alpha_T) | 24 | -0.001 | 0.4944 | 1 | -0.011 | t-test p=0.5214 |
| **H4b** | `cloud-q06` | T=0 vs T=0.8, K=2 | Wilcoxon(alpha_0 > alpha_T) | 24 | 0.001 | 0.3735 | 1 | 0.006 | t-test p=0.4882 |
| **H4b** | `cloud-q06` | T=0 vs T=0.8, K=4 | Wilcoxon(alpha_0 > alpha_T) | 24 | -0.013 | 0.3524 | 1 | -0.116 | t-test p=0.7117 |
| **H4b** | `cloud-q06` | T=0 vs T=0.8, K=8 | Wilcoxon(alpha_0 > alpha_T) | 24 | -0.001 | 0.2544 | 1 | -0.005 | t-test p=0.5088 |
| **H1** | `cloud-q06-long` | T=0, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.580 | 9.09e-06 | 0.0002227 | -9.708 | t-test p=8.911e-25 |
| **H5** | `cloud-q06-long` | T=0, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.882 | 1 | 1 | -1.265 | t-test p=1 |
| **H1** | `cloud-q06-long` | T=0, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.453 | 9.081e-06 | 0.0002227 | -8.924 | t-test p=6.065e-24 |
| **H5** | `cloud-q06-long` | T=0, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 0.846 | 1 | 1 | -1.093 | t-test p=1 |
| **H1** | `cloud-q06-long` | T=0, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.352 | 9.054e-06 | 0.0002227 | -8.048 | t-test p=6.335e-23 |
| **H5** | `cloud-q06-long` | T=0, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.748 | 0.9999 | 1 | -1.084 | t-test p=1 |
| **H1** | `cloud-q06-long` | T=0, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.284 | 9.027e-06 | 0.0002227 | -7.273 | t-test p=6.266e-22 |
| **H5** | `cloud-q06-long` | T=0, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.594 | 0.9999 | 1 | -1.154 | t-test p=1 |
| **H1** | `cloud-q06-long` | T=0.8, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.584 | 9.099e-06 | 0.0002227 | -15.673 | t-test p=1.569e-29 |
| **H5** | `cloud-q06-long` | T=0.8, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.861 | 1 | 1 | -3.175 | t-test p=1 |
| **H1** | `cloud-q06-long` | T=0.8, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.442 | 5.96e-08 | 1.907e-06 | -15.304 | t-test p=2.709e-29 |
| **H5** | `cloud-q06-long` | T=0.8, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 0.847 | 1 | 1 | -1.900 | t-test p=1 |
| **H1** | `cloud-q06-long` | T=0.8, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.333 | 9.099e-06 | 0.0002227 | -12.754 | t-test p=1.756e-27 |
| **H5** | `cloud-q06-long` | T=0.8, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.762 | 1 | 1 | -1.576 | t-test p=1 |
| **H1** | `cloud-q06-long` | T=0.8, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.284 | 5.96e-08 | 1.907e-06 | -10.600 | t-test p=1.203e-25 |
| **H5** | `cloud-q06-long` | T=0.8, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.564 | 1 | 1 | -1.960 | t-test p=1 |
| **H3** | `cloud-q06-long` | T=0, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 0.000267 | 0.001068 | 19.050 | best_K=1 |
| **H3** | `cloud-q06-long` | T=0.8, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 7.608e-10 | 5.325e-09 | 45.400 | best_K=1 |
| **H4a** | `cloud-q06-long` | T=0, K=1 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0003709 | 0.007915 | 15.799 | code=0.963, fact=0.753, story=0.691 |
| **H4a** | `cloud-q06-long` | T=0, K=2 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0008027 | 0.008009 | 14.255 | code=0.938, fact=0.745, story=0.681 |
| **H4a** | `cloud-q06-long` | T=0, K=4 | Kruskal-Wallis(alpha) | 24 | n/a | 0.000779 | 0.008009 | 14.315 | code=0.947, fact=0.723, story=0.677 |
| **H4a** | `cloud-q06-long` | T=0, K=8 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0007392 | 0.008009 | 14.420 | code=0.949, fact=0.718, story=0.697 |
| **H4a** | `cloud-q06-long` | T=0.8, K=1 | Kruskal-Wallis(alpha) | 24 | n/a | 5.643e-05 | 0.001806 | 19.565 | code=0.900, fact=0.779, story=0.680 |
| **H4a** | `cloud-q06-long` | T=0.8, K=2 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0003717 | 0.007915 | 15.795 | code=0.908, fact=0.749, story=0.713 |
| **H4a** | `cloud-q06-long` | T=0.8, K=4 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0005118 | 0.008009 | 15.155 | code=0.903, fact=0.778, story=0.706 |
| **H4a** | `cloud-q06-long` | T=0.8, K=8 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0001613 | 0.004515 | 17.465 | code=0.885, fact=0.773, story=0.684 |
| **H4b** | `cloud-q06-long` | T=0 vs T=0.8, K=1 | Wilcoxon(alpha_0 > alpha_T) | 24 | 0.016 | 0.1653 | 1 | 0.177 | t-test p=0.1975 |
| **H4b** | `cloud-q06-long` | T=0 vs T=0.8, K=2 | Wilcoxon(alpha_0 > alpha_T) | 24 | -0.002 | 0.6159 | 1 | -0.019 | t-test p=0.537 |
| **H4b** | `cloud-q06-long` | T=0 vs T=0.8, K=4 | Wilcoxon(alpha_0 > alpha_T) | 24 | -0.013 | 0.5833 | 1 | -0.119 | t-test p=0.7171 |
| **H4b** | `cloud-q06-long` | T=0 vs T=0.8, K=8 | Wilcoxon(alpha_0 > alpha_T) | 24 | 0.007 | 0.4058 | 1 | 0.071 | t-test p=0.3649 |
| **H1** | `cloud-q17` | T=0, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.577 | 8.956e-06 | 0.0002227 | -9.999 | t-test p=4.553e-25 |
| **H5** | `cloud-q17` | T=0, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.882 | 1 | 1 | -1.257 | t-test p=1 |
| **H1** | `cloud-q17` | T=0, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.444 | 8.939e-06 | 0.0002227 | -10.242 | t-test p=2.634e-25 |
| **H5** | `cloud-q17` | T=0, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 0.856 | 1 | 1 | -1.147 | t-test p=1 |
| **H1** | `cloud-q17` | T=0, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.331 | 8.886e-06 | 0.0002227 | -9.820 | t-test p=6.873e-25 |
| **H5** | `cloud-q17` | T=0, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.790 | 0.9997 | 1 | -0.957 | t-test p=0.9999 |
| **H1** | `cloud-q17` | T=0, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.264 | 9.045e-06 | 0.0002227 | -9.057 | t-test p=4.33e-24 |
| **H5** | `cloud-q17` | T=0, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.630 | 1 | 1 | -1.129 | t-test p=1 |
| **H1** | `cloud-q17` | T=0.8, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.577 | 9.09e-06 | 0.0002227 | -16.668 | t-test p=3.825e-30 |
| **H5** | `cloud-q17` | T=0.8, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.872 | 1 | 1 | -2.876 | t-test p=1 |
| **H1** | `cloud-q17` | T=0.8, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.434 | 9.09e-06 | 0.0002227 | -17.312 | t-test p=1.606e-30 |
| **H5** | `cloud-q17` | T=0.8, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 0.861 | 1 | 1 | -2.014 | t-test p=1 |
| **H1** | `cloud-q17` | T=0.8, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.320 | 9.054e-06 | 0.0002227 | -13.776 | t-test p=3.009e-28 |
| **H5** | `cloud-q17` | T=0.8, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.792 | 1 | 1 | -1.527 | t-test p=1 |
| **H1** | `cloud-q17` | T=0.8, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.257 | 5.96e-08 | 1.907e-06 | -13.433 | t-test p=5.367e-28 |
| **H5** | `cloud-q17` | T=0.8, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.623 | 1 | 1 | -1.954 | t-test p=1 |
| **H3** | `cloud-q17` | T=0, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 0.007214 | 0.008252 | 12.050 | best_K=1 |
| **H3** | `cloud-q17` | T=0.8, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 2.92e-09 | 1.752e-08 | 42.650 | best_K=1 |
| **H4a** | `cloud-q17` | T=0, K=1 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0005772 | 0.008009 | 14.915 | code=0.982, fact=0.744, story=0.749 |
| **H4a** | `cloud-q17` | T=0, K=2 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0005436 | 0.008009 | 15.035 | code=0.969, fact=0.765, story=0.720 |
| **H4a** | `cloud-q17` | T=0, K=4 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0005568 | 0.008009 | 14.987 | code=0.981, fact=0.744, story=0.742 |
| **H4a** | `cloud-q17` | T=0, K=8 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0004559 | 0.008009 | 15.387 | code=0.973, fact=0.748, story=0.738 |
| **H4a** | `cloud-q17` | T=0.8, K=1 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0005685 | 0.008009 | 14.945 | code=0.947, fact=0.787, story=0.767 |
| **H4a** | `cloud-q17` | T=0.8, K=2 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0001534 | 0.004448 | 17.565 | code=0.918, fact=0.797, story=0.747 |
| **H4a** | `cloud-q17` | T=0.8, K=4 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0003005 | 0.006912 | 16.220 | code=0.931, fact=0.798, story=0.753 |
| **H4a** | `cloud-q17` | T=0.8, K=8 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0002055 | 0.005134 | 16.980 | code=0.922, fact=0.795, story=0.755 |
| **H4b** | `cloud-q17` | T=0 vs T=0.8, K=1 | Wilcoxon(alpha_0 > alpha_T) | 24 | -0.009 | 0.6784 | 1 | -0.129 | t-test p=0.7336 |
| **H4b** | `cloud-q17` | T=0 vs T=0.8, K=2 | Wilcoxon(alpha_0 > alpha_T) | 24 | -0.003 | 0.4609 | 1 | -0.034 | t-test p=0.5654 |
| **H4b** | `cloud-q17` | T=0 vs T=0.8, K=4 | Wilcoxon(alpha_0 > alpha_T) | 24 | -0.005 | 0.4387 | 1 | -0.053 | t-test p=0.602 |
| **H4b** | `cloud-q17` | T=0 vs T=0.8, K=8 | Wilcoxon(alpha_0 > alpha_T) | 24 | -0.005 | 0.5279 | 1 | -0.058 | t-test p=0.61 |
| **H1** | `cloud-q17-long` | T=0, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.566 | 9.072e-06 | 0.0002227 | -11.050 | t-test p=4.653e-26 |
| **H5** | `cloud-q17-long` | T=0, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.895 | 1 | 1 | -1.287 | t-test p=1 |
| **H1** | `cloud-q17-long` | T=0, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.434 | 9.018e-06 | 0.0002227 | -10.532 | t-test p=1.391e-25 |
| **H5** | `cloud-q17-long` | T=0, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 0.869 | 1 | 1 | -1.148 | t-test p=1 |
| **H1** | `cloud-q17-long` | T=0, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.315 | 9.045e-06 | 0.0002227 | -10.806 | t-test p=7.754e-26 |
| **H5** | `cloud-q17-long` | T=0, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.816 | 0.9995 | 1 | -0.914 | t-test p=0.9999 |
| **H1** | `cloud-q17-long` | T=0, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.247 | 9.09e-06 | 0.0002227 | -9.919 | t-test p=5.463e-25 |
| **H5** | `cloud-q17-long` | T=0, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.655 | 0.9999 | 1 | -1.082 | t-test p=1 |
| **H1** | `cloud-q17-long` | T=0.8, K=1 | Wilcoxon(calls/tok < 1) | 24 | 0.570 | 9.099e-06 | 0.0002227 | -17.068 | t-test p=2.223e-30 |
| **H5** | `cloud-q17-long` | T=0.8, K=1 | Wilcoxon(log e2e_x > 0) | 24 | 0.876 | 1 | 1 | -2.982 | t-test p=1 |
| **H1** | `cloud-q17-long` | T=0.8, K=2 | Wilcoxon(calls/tok < 1) | 24 | 0.423 | 9.099e-06 | 0.0002227 | -19.548 | t-test p=9.895e-32 |
| **H5** | `cloud-q17-long` | T=0.8, K=2 | Wilcoxon(log e2e_x > 0) | 24 | 0.873 | 1 | 1 | -2.036 | t-test p=1 |
| **H1** | `cloud-q17-long` | T=0.8, K=4 | Wilcoxon(calls/tok < 1) | 24 | 0.310 | 9.099e-06 | 0.0002227 | -14.584 | t-test p=8.17e-29 |
| **H5** | `cloud-q17-long` | T=0.8, K=4 | Wilcoxon(log e2e_x > 0) | 24 | 0.799 | 1 | 1 | -1.466 | t-test p=1 |
| **H1** | `cloud-q17-long` | T=0.8, K=8 | Wilcoxon(calls/tok < 1) | 24 | 0.243 | 5.96e-08 | 1.907e-06 | -13.700 | t-test p=3.415e-28 |
| **H5** | `cloud-q17-long` | T=0.8, K=8 | Wilcoxon(log e2e_x > 0) | 24 | 0.639 | 1 | 1 | -1.754 | t-test p=1 |
| **H3** | `cloud-q17-long` | T=0, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 0.004126 | 0.008252 | 13.250 | best_K=1 |
| **H3** | `cloud-q17-long` | T=0.8, K in [1, 2, 4, 8] | Friedman(log e2e_x) | 24 | 1.000 | 4.831e-08 | 2.416e-07 | 36.900 | best_K=1 |
| **H4a** | `cloud-q17-long` | T=0, K=1 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0003731 | 0.007915 | 15.787 | code=0.991, fact=0.784, story=0.748 |
| **H4a** | `cloud-q17-long` | T=0, K=2 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0005966 | 0.008009 | 14.849 | code=0.974, fact=0.790, story=0.731 |
| **H4a** | `cloud-q17-long` | T=0, K=4 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0004616 | 0.008009 | 15.362 | code=0.982, fact=0.791, story=0.738 |
| **H4a** | `cloud-q17-long` | T=0, K=8 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0004543 | 0.008009 | 15.393 | code=0.976, fact=0.773, story=0.752 |
| **H4a** | `cloud-q17-long` | T=0.8, K=1 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0007447 | 0.008009 | 14.405 | code=0.948, fact=0.798, story=0.769 |
| **H4a** | `cloud-q17-long` | T=0.8, K=2 | Kruskal-Wallis(alpha) | 24 | n/a | 9.684e-05 | 0.003002 | 18.485 | code=0.923, fact=0.805, story=0.767 |
| **H4a** | `cloud-q17-long` | T=0.8, K=4 | Kruskal-Wallis(alpha) | 24 | n/a | 0.0001975 | 0.005134 | 17.060 | code=0.936, fact=0.805, story=0.756 |
| **H4a** | `cloud-q17-long` | T=0.8, K=8 | Kruskal-Wallis(alpha) | 24 | n/a | 0.00017 | 0.004589 | 17.360 | code=0.929, fact=0.809, story=0.758 |
| **H4b** | `cloud-q17-long` | T=0 vs T=0.8, K=1 | Wilcoxon(alpha_0 > alpha_T) | 24 | 0.003 | 0.4387 | 1 | 0.046 | t-test p=0.4112 |
| **H4b** | `cloud-q17-long` | T=0 vs T=0.8, K=2 | Wilcoxon(alpha_0 > alpha_T) | 24 | 0.000 | 0.4832 | 1 | 0.002 | t-test p=0.4954 |
| **H4b** | `cloud-q17-long` | T=0 vs T=0.8, K=4 | Wilcoxon(alpha_0 > alpha_T) | 24 | 0.004 | 0.4277 | 1 | 0.057 | t-test p=0.3917 |
| **H4b** | `cloud-q17-long` | T=0 vs T=0.8, K=8 | Wilcoxon(alpha_0 > alpha_T) | 24 | 0.001 | 0.4387 | 1 | 0.017 | t-test p=0.4676 |
| **H6** | `pooled` | config_means | Spearman(calibrated_x, decode_x) | 32 | 0.989 | 5.522e-27 | 5.522e-27 | 1.000 | break_even_acc=100.0%, MAE=0.038 |
| **H6** | `pooled` | all_prompts | Spearman(calibrated_x, decode_x) | 768 | 0.974 | <1e-300 | <1e-300 | 0.867 | break_even_acc=86.7%, MAE=0.048 |

## 4. 贪心输出一致子集

只保留每次重复的词元 ID 和停止原因都与基线相同的提示词。该子集仅用于敏感性分析。

| 目录 | K | 匹配提示数 / 总数 | 全体加速比 | 匹配子集加速比 |
| --- | ---: | ---: | ---: | ---: |
| cloud-q06 | 1 | 14 / 24 | 0.859× | 0.878× |
| cloud-q06 | 2 | 15 / 24 | 0.830× | 0.882× |
| cloud-q06 | 4 | 11 / 24 | 0.728× | 0.845× |
| cloud-q06 | 8 | 13 / 24 | 0.567× | 0.734× |
| cloud-q06-long | 1 | 11 / 24 | 0.882× | 0.919× |
| cloud-q06-long | 2 | 12 / 24 | 0.846× | 0.926× |
| cloud-q06-long | 4 | 8 / 24 | 0.748× | 0.949× |
| cloud-q06-long | 8 | 10 / 24 | 0.594× | 0.851× |
| cloud-q17 | 1 | 15 / 24 | 0.882× | 0.897× |
| cloud-q17 | 2 | 15 / 24 | 0.856× | 0.899× |
| cloud-q17 | 4 | 12 / 24 | 0.790× | 0.906× |
| cloud-q17 | 8 | 13 / 24 | 0.630× | 0.775× |
| cloud-q17-long | 1 | 11 / 24 | 0.895× | 0.924× |
| cloud-q17-long | 2 | 12 / 24 | 0.869× | 0.926× |
| cloud-q17-long | 4 | 9 / 24 | 0.816× | 0.986× |
| cloud-q17-long | 8 | 10 / 24 | 0.655× | 0.874× |
