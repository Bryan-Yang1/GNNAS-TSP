# Policy C public evaluation tables

The 10s and 60s results cover the same 151 public instances and three solver seeds per instance. There is one model training seed, seed 0. GNN and random forest were chosen on development validation data. SBS is fixed LKH, selected on training data. The virtual best solver (VBS) is an oracle over the five configured solver outcomes.

Reference gaps are `100 × (tour cost − reference cost) / reference cost`. The references comprise 59 published optima and 92 audited campaign tours. A negative gap indicates a tour below its campaign reference cost. Solver-only budgets limit solver execution. Total-budget replay deducts measured median selection and routing time plus solver staging, then reads feasible incumbents within the remaining allowance from the same-host traces.

`NA` indicates that no unconditional gap is reported because at least one pair has no tour. An asterisk marks a successful-only mean. Every unmarked group gap includes all pairs.

## Public performance

| Budget | Accounting | Method | Mean gap (%) | Successful-only mean gap (%) | Median gap (%) | p90 gap (%) | No tour |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10s | Solver only | GNN | -0.02734 | -0.02734 | -0.00687 | 0.00000 | 0/453 |
| 10s | Solver only | Random forest | -0.02036 | -0.02036 | -0.00523 | 0.00538 | 0/453 |
| 10s | Solver only | Fixed LKH | -0.00598 | -0.00598 | 0.00000 | 0.03110 | 0/453 |
| 10s | Solver only | VBS | -0.03139 | -0.03139 | -0.01871 | 0.00000 | 0/453 |
| 10s | Total-budget replay | GNN | NA | -0.02724* | -0.00687 | 0.00000 | 12/453 |
| 10s | Total-budget replay | Random forest | -0.02033 | -0.02033 | -0.00523 | 0.00585 | 0/453 |
| 10s | Total-budget replay | Fixed LKH | -0.00598 | -0.00598 | 0.00000 | 0.03110 | 0/453 |
| 10s | Total-budget replay | VBS | -0.03139 | -0.03139 | -0.01871 | 0.00000 | 0/453 |
| 60s | Solver only | GNN | -0.02610 | -0.02610 | -0.01338 | 0.00014 | 0/453 |
| 60s | Solver only | Random forest | 0.00075 | 0.00075 | 0.00000 | 0.05105 | 0/453 |
| 60s | Solver only | Fixed LKH | 0.01865 | 0.01865 | 0.00026 | 0.06105 | 0/453 |
| 60s | Solver only | VBS | -0.03183 | -0.03183 | -0.01943 | 0.00000 | 0/453 |
| 60s | Total-budget replay | GNN | -0.02610 | -0.02610 | -0.01338 | 0.00014 | 0/453 |
| 60s | Total-budget replay | Random forest | 0.00075 | 0.00075 | 0.00000 | 0.05105 | 0/453 |
| 60s | Total-budget replay | Fixed LKH | 0.01865 | 0.01865 | 0.00026 | 0.06105 | 0/453 |
| 60s | Total-budget replay | VBS | -0.03183 | -0.03183 | -0.01943 | 0.00000 | 0/453 |

## Primary solver-only GNN versus SBS inference

The prespecified paired tests use the 151 instance means across the three solver seeds. The effect is GNN minus SBS in percentage points. Confidence intervals use 10,000 paired bootstrap draws. Each two-sided randomization test uses 100,000 sign flips with a plus-one correction. The test assumes that instance differences are independent and symmetric around zero under the null. Holm correction covers the two cutoffs. The smallest raw p-value resolved by this procedure is 1/100,001. The table displays rounded estimates.

| Budget | Mean difference (pp) | 95% bootstrap CI (pp) | Raw p | Holm-adjusted p |
| --- | --- | --- | --- | --- |
| 10s | -0.02136 | [-0.02468, -0.01809] | 1.0e-05 | 2.0e-05 |
| 60s | -0.04475 | [-0.05173, -0.03764] | 1.0e-05 | 2.0e-05 |

## Paired comparisons and informative instances

Win, tie, loss and incomplete counts are out of 151. Ties use exact sums of the three raw tour costs. Gap comparisons use instances with three successful pairs for both methods. Failure losses count instances where the first method produced fewer tours than the second. The RF and total-budget comparisons are descriptive.

| Budget | Accounting | Contrast | W/T/L/I | Non-ties | First method failure losses | Complete-pair gap difference (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| 10s | Solver only | GNN vs Random forest | 91/42/18/0 | 109 | 0 | -0.00698 |
| 10s | Solver only | GNN vs Fixed LKH | 100/50/1/0 | 101 | 0 | -0.02136 |
| 10s | Solver only | Random forest vs Fixed LKH | 89/44/18/0 | 107 | 0 | -0.01438 |
| 10s | Total-budget replay | GNN vs Random forest | 88/38/21/4 | 109 | 4 | -0.00657 |
| 10s | Total-budget replay | GNN vs Fixed LKH | 99/43/5/4 | 104 | 4 | -0.02121 |
| 10s | Total-budget replay | Random forest vs Fixed LKH | 89/43/19/0 | 108 | 0 | -0.01434 |
| 60s | Solver only | GNN vs Random forest | 56/78/17/0 | 73 | 0 | -0.02685 |
| 60s | Solver only | GNN vs Fixed LKH | 102/35/14/0 | 116 | 0 | -0.04475 |
| 60s | Solver only | Random forest vs Fixed LKH | 54/97/0/0 | 54 | 0 | -0.01790 |
| 60s | Total-budget replay | GNN vs Random forest | 56/78/17/0 | 73 | 0 | -0.02685 |
| 60s | Total-budget replay | GNN vs Fixed LKH | 102/35/14/0 | 116 | 0 | -0.04475 |
| 60s | Total-budget replay | Random forest vs Fixed LKH | 54/97/0/0 | 54 | 0 | -0.01790 |

## Headroom closed relative to SBS and VBS

Aggregate closure divides the mean improvement over SBS by the mean SBS-to-VBS gap on jointly complete instances. Per-instance median closure uses jointly complete instances with strictly positive SBS-to-VBS headroom. All reference-gap means still include tied instances with tours. Negative closure denotes a loss relative to SBS.

| Budget | Accounting | Method | Jointly complete | Positive headroom | SBS=VBS | Mean headroom (pp) | Aggregate closure (%) | Median closure (%) | Losses on SBS=VBS | Failures on SBS=VBS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10s | Solver only | GNN | 151 | 106 | 45 | 0.02541 | 84.07 | 93.00 | 1 | 0 |
| 10s | Solver only | Random forest | 151 | 106 | 45 | 0.02541 | 56.61 | 65.86 | 6 | 0 |
| 10s | Total-budget replay | GNN | 147 | 104 | 45 | 0.02554 | 83.03 | 93.98 | 3 | 2 |
| 10s | Total-budget replay | Random forest | 151 | 106 | 45 | 0.02541 | 56.46 | 65.86 | 6 | 0 |
| 60s | Solver only | GNN | 151 | 110 | 41 | 0.05048 | 88.65 | 95.63 | 7 | 0 |
| 60s | Solver only | Random forest | 151 | 110 | 41 | 0.05048 | 35.46 | 0.00 | 0 | 0 |
| 60s | Total-budget replay | GNN | 151 | 110 | 41 | 0.05048 | 88.65 | 95.63 | 7 | 0 |
| 60s | Total-budget replay | Random forest | 151 | 110 | 41 | 0.05048 | 35.46 | 0.00 | 0 | 0 |

## Training and solver seeds

The source artifacts contain training seed 0. The spread across the three solver seeds describes solver repetitions and model-seed variability is unavailable. The following per-seed gaps use successful pairs only and carry an asterisk when a tour is missing.

| Budget | Accounting | Method | 2000003 | 2000029 | 2000039 | Across-solver-seed SD (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| 10s | Solver only | GNN | -0.02631 | -0.02791 | -0.02780 | 0.00089 |
| 10s | Solver only | Random forest | -0.02003 | -0.02148 | -0.01959 | 0.00099 |
| 10s | Solver only | Fixed LKH | -0.00462 | -0.00629 | -0.00704 | 0.00124 |
| 10s | Solver only | VBS | -0.03123 | -0.03156 | -0.03138 | 0.00017 |
| 10s | Total-budget replay | GNN | -0.02623* | -0.02829* | -0.02721* | 0.00103 |
| 10s | Total-budget replay | Random forest | -0.02003 | -0.02137 | -0.01959 | 0.00093 |
| 10s | Total-budget replay | Fixed LKH | -0.00462 | -0.00629 | -0.00704 | 0.00124 |
| 10s | Total-budget replay | VBS | -0.03123 | -0.03156 | -0.03138 | 0.00017 |
| 60s | Solver only | GNN | -0.02589 | -0.02688 | -0.02554 | 0.00070 |
| 60s | Solver only | Random forest | 0.00244 | 0.00095 | -0.00113 | 0.00179 |
| 60s | Solver only | Fixed LKH | 0.02043 | 0.01899 | 0.01654 | 0.00197 |
| 60s | Solver only | VBS | -0.03189 | -0.03196 | -0.03164 | 0.00017 |
| 60s | Total-budget replay | GNN | -0.02589 | -0.02688 | -0.02554 | 0.00070 |
| 60s | Total-budget replay | Random forest | 0.00244 | 0.00095 | -0.00113 | 0.00179 |
| 60s | Total-budget replay | Fixed LKH | 0.02043 | 0.01899 | 0.01654 | 0.00197 |
| 60s | Total-budget replay | VBS | -0.03189 | -0.03196 | -0.03164 | 0.00017 |

## Solver choices and standalone controls

Selector counts are out of 151 instances and sum over all choices including failures. VBS can vary by solver seed and is reported over 453 instance-seed pairs. The standalone control rows report solver-only mean reference gaps.

| Budget | Accounting | Method | Units | CLK | EAX | LKH | MAOS | CONCORDE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10s | Solver only | GNN | Instances | 0 | 0 | 20 | 5 | 126 |
| 10s | Solver only | Random forest | Instances | 0 | 0 | 36 | 110 | 5 |
| 10s | Solver only | Fixed LKH | Instances | 0 | 0 | 151 | 0 | 0 |
| 10s | Solver only | VBS | Instance-seed pairs | 133 | 106 | 35 | 43 | 136 |
| 10s | Total-budget replay | GNN | Instances | 0 | 0 | 20 | 5 | 126 |
| 10s | Total-budget replay | Random forest | Instances | 0 | 0 | 36 | 110 | 5 |
| 10s | Total-budget replay | Fixed LKH | Instances | 0 | 0 | 151 | 0 | 0 |
| 10s | Total-budget replay | VBS | Instance-seed pairs | 133 | 106 | 35 | 43 | 136 |
| 60s | Solver only | GNN | Instances | 28 | 0 | 3 | 1 | 119 |
| 60s | Solver only | Random forest | Instances | 0 | 0 | 88 | 1 | 62 |
| 60s | Solver only | Fixed LKH | Instances | 0 | 0 | 151 | 0 | 0 |
| 60s | Solver only | VBS | Instance-seed pairs | 127 | 189 | 16 | 23 | 98 |
| 60s | Total-budget replay | GNN | Instances | 28 | 0 | 3 | 1 | 119 |
| 60s | Total-budget replay | Random forest | Instances | 0 | 0 | 88 | 1 | 62 |
| 60s | Total-budget replay | Fixed LKH | Instances | 0 | 0 | 151 | 0 | 0 |
| 60s | Total-budget replay | VBS | Instance-seed pairs | 127 | 189 | 16 | 23 | 98 |

For the solver-only VBS distribution, equal minimum costs share one unit of credit per instance-seed pair. This accounts for ties in the selection-frequency figure.

| Budget | Pairs with tied minimum | CLK | EAX | LKH | MAOS | CONCORDE |
| --- | --- | --- | --- | --- | --- | --- |
| 10s | 185 | 67.65 | 79.15 | 40.48 | 77.98 | 187.73 |
| 60s | 228 | 54.52 | 140.43 | 34.27 | 57.93 | 165.85 |

| Budget | Solver | Mean gap (%) | No tour |
| --- | --- | --- | --- |
| 10s | CLK | -0.00204 | 0/453 |
| 10s | EAX | -0.01448 | 0/453 |
| 10s | LKH | -0.00598 | 0/453 |
| 10s | MAOS | -0.02055 | 0/453 |
| 10s | CONCORDE | -0.02285 | 0/453 |
| 60s | CLK | -0.00736 | 0/453 |
| 60s | EAX | -0.02786 | 0/453 |
| 60s | LKH | 0.01865 | 0/453 |
| 60s | MAOS | -0.02034 | 0/453 |
| 60s | CONCORDE | -0.02873 | 0/453 |

The strongest observed standalone solver is a descriptive public-set control ranked by failures and mean gap. The primary comparison uses training-selected LKH.

| Budget | Selector | Strongest observed standalone | W/T/L/I | Selector minus standalone (pp) |
| --- | --- | --- | --- | --- |
| 10s | GNN | CONCORDE | 7/138/6/0 | -0.00450 |
| 10s | Random forest | CONCORDE | 22/35/94/0 | 0.00248 |
| 60s | GNN | CONCORDE | 3/128/20/0 | 0.00263 |
| 60s | Random forest | CONCORDE | 3/92/56/0 | 0.02949 |

## Selection latency

Both GNN checkpoints have 268,807 trainable parameters. We measured batch-one execution on one AMD EPYC 9654 core on the experiment host, with 1 warmup and 5 measured repetitions per instance. The median and p95 summarize per-instance medians. Both models were already resident. End-to-end time includes fresh feature extraction or graph construction and Policy C routing. Model-only time uses an already formed input.

| Budget | Nodes | n | GNN model (ms) | GNN end-to-end (ms) | RF model (ms) | RF end-to-end (ms) | Routing (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10s | 001-100 | 16 | 23.8 / 46.4 | 25.4 / 49.7 | 35.1 / 35.4 | 59.6 / 66.4 | 0.7 / 0.9 |
| 10s | 101-250 | 59 | 219.7 / 494.2 | 226.3 / 503.6 | 35.3 / 35.5 | 93.9 / 116.8 | 1.5 / 2.3 |
| 10s | 251-500 | 61 | 1386.2 / 2318.2 | 1392.6 / 2338.0 | 35.3 / 35.6 | 170.3 / 206.4 | 3.5 / 5.3 |
| 10s | 501-750 | 8 | 5388.0 / 6895.8 | 5426.2 / 6989.6 | 35.7 / 35.9 | 363.6 / 565.5 | 10.4 / 13.1 |
| 10s | 751-1000 | 7 | 9852.7 / 14244.4 | 9962.3 / 14305.8 | 35.8 / 36.0 | 618.4 / 997.4 | 17.0 / 22.1 |
| 10s | all | 151 | 515.6 / 6837.0 | 526.4 / 6934.8 | 35.3 / 35.7 | 119.8 / 450.4 | 2.4 / 13.0 |
| 60s | 001-100 | 16 | 23.9 / 44.8 | 25.4 / 45.9 | 35.1 / 35.4 | 58.5 / 66.9 | 0.7 / 0.9 |
| 60s | 101-250 | 59 | 213.1 / 524.3 | 213.7 / 526.0 | 35.5 / 35.7 | 94.4 / 114.5 | 1.6 / 2.3 |
| 60s | 251-500 | 61 | 1296.1 / 2338.1 | 1306.0 / 2349.3 | 35.5 / 35.8 | 170.3 / 206.9 | 3.4 / 5.3 |
| 60s | 501-750 | 8 | 5503.0 / 6894.4 | 5540.3 / 6916.9 | 35.7 / 35.9 | 361.2 / 559.4 | 10.2 / 13.1 |
| 60s | 751-1000 | 7 | 10168.0 / 14520.2 | 10230.9 / 14496.2 | 35.8 / 35.9 | 625.1 / 967.1 | 17.1 / 22.4 |
| 60s | all | 151 | 586.8 / 6829.4 | 606.9 / 6853.3 | 35.5 / 35.8 | 119.0 / 471.5 | 2.4 / 13.0 |

## Verified-optimum time to target

Total-budget PAR10 covers the 59 published-optimum instances and three solver seeds. Each successful pair uses the first verified target hit. Each miss contributes ten times the budget.

| Budget | Method | Target hits | Mean PAR10 (s) |
| --- | --- | --- | --- |
| 10s | GNN | 139/177 | 23.04 |
| 10s | Random forest | 127/177 | 28.75 |
| 10s | Fixed LKH | 125/177 | 29.71 |
| 10s | VBS | 159/177 | 10.51 |
| 60s | GNN | 131/177 | 160.22 |
| 60s | Random forest | 158/177 | 67.07 |
| 60s | Fixed LKH | 121/177 | 190.26 |
| 60s | VBS | 172/177 | 18.24 |

## Reference source

Each method column shows mean reference gap in percent with the number of failed instance-seed pairs in parentheses.

| Budget | Accounting | Group | Instances | GNN | Random forest | Fixed LKH | VBS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10s | Solver only | Campaign tour | 92 | -0.04559 (0) | -0.03670 (0) | -0.01677 (0) | -0.05161 (0) |
| 10s | Solver only | Published optimum | 59 | 0.00111 (0) | 0.00511 (0) | 0.01083 (0) | 0.00014 (0) |
| 10s | Total-budget replay | Campaign tour | 92 | -0.04579* (6) | -0.03664 (0) | -0.01677 (0) | -0.05161 (0) |
| 10s | Total-budget replay | Published optimum | 59 | 0.00204* (6) | 0.00511 (0) | 0.01083 (0) | 0.00014 (0) |
| 60s | Solver only | Campaign tour | 92 | -0.04699 (0) | -0.00149 (0) | 0.02130 (0) | -0.05224 (0) |
| 60s | Solver only | Published optimum | 59 | 0.00647 (0) | 0.00426 (0) | 0.01453 (0) | 0.00000 (0) |
| 60s | Total-budget replay | Campaign tour | 92 | -0.04699 (0) | -0.00149 (0) | 0.02130 (0) | -0.05224 (0) |
| 60s | Total-budget replay | Published optimum | 59 | 0.00647 (0) | 0.00426 (0) | 0.01453 (0) | 0.00000 (0) |

## Instance family

Each method column shows mean reference gap in percent with the number of failed instance-seed pairs in parentheses.

| Budget | Accounting | Group | Instances | GNN | Random forest | Fixed LKH | VBS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10s | Solver only | TNM | 118 | -0.03508 (0) | -0.02615 (0) | -0.00775 (0) | -0.04017 (0) |
| 10s | Solver only | TSPLIB | 18 | 0.00000 (0) | 0.00000 (0) | 0.00000 (0) | 0.00000 (0) |
| 10s | Solver only | VLSI | 15 | 0.00071 (0) | 0.00071 (0) | 0.00071 (0) | 0.00000 (0) |
| 10s | Total-budget replay | TNM | 118 | -0.03505* (6) | -0.02610 (0) | -0.00775 (0) | -0.04017 (0) |
| 10s | Total-budget replay | TSPLIB | 18 | 0.00000 (0) | 0.00000 (0) | 0.00000 (0) | 0.00000 (0) |
| 10s | Total-budget replay | VLSI | 15 | 0.00472* (6) | 0.00071 (0) | 0.00071 (0) | 0.00000 (0) |
| 60s | Solver only | TNM | 118 | -0.03340 (0) | 0.00087 (0) | 0.02378 (0) | -0.04073 (0) |
| 60s | Solver only | TSPLIB | 18 | 0.00000 (0) | 0.00000 (0) | 0.00000 (0) | 0.00000 (0) |
| 60s | Solver only | VLSI | 15 | 0.00000 (0) | 0.00071 (0) | 0.00071 (0) | 0.00000 (0) |
| 60s | Total-budget replay | TNM | 118 | -0.03340 (0) | 0.00087 (0) | 0.02378 (0) | -0.04073 (0) |
| 60s | Total-budget replay | TSPLIB | 18 | 0.00000 (0) | 0.00000 (0) | 0.00000 (0) | 0.00000 (0) |
| 60s | Total-budget replay | VLSI | 15 | 0.00000 (0) | 0.00071 (0) | 0.00071 (0) | 0.00000 (0) |

## Instance size

Each method column shows mean reference gap in percent with the number of failed instance-seed pairs in parentheses.

| Budget | Accounting | Group | Instances | GNN | Random forest | Fixed LKH | VBS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10s | Solver only | 001-100 | 16 | -0.00003 (0) | 0.00703 (0) | 0.00650 (0) | -0.00004 (0) |
| 10s | Solver only | 101-250 | 59 | -0.01730 (0) | -0.00898 (0) | 0.00703 (0) | -0.02019 (0) |
| 10s | Solver only | 251-500 | 61 | -0.04879 (0) | -0.04083 (0) | -0.02139 (0) | -0.05209 (0) |
| 10s | Solver only | 501-750 | 8 | -0.00715 (0) | -0.01130 (0) | -0.00715 (0) | -0.02448 (0) |
| 10s | Solver only | 751-1000 | 7 | -0.01057 (0) | -0.01094 (0) | -0.00859 (0) | -0.02493 (0) |
| 10s | Total-budget replay | 001-100 | 16 | -0.00003 (0) | 0.00703 (0) | 0.00650 (0) | -0.00004 (0) |
| 10s | Total-budget replay | 101-250 | 59 | -0.01730 (0) | -0.00898 (0) | 0.00703 (0) | -0.02019 (0) |
| 10s | Total-budget replay | 251-500 | 61 | -0.04879 (0) | -0.04083 (0) | -0.02139 (0) | -0.05209 (0) |
| 10s | Total-budget replay | 501-750 | 8 | -0.00076 (0) | -0.01130 (0) | -0.00715 (0) | -0.02448 (0) |
| 10s | Total-budget replay | 751-1000 | 7 | -0.00039* (12) | -0.01010 (0) | -0.00859 (0) | -0.02493 (0) |
| 60s | Solver only | 001-100 | 16 | 0.02363 (0) | 0.00995 (0) | 0.01512 (0) | -0.00004 (0) |
| 60s | Solver only | 101-250 | 59 | -0.01685 (0) | -0.00387 (0) | 0.02165 (0) | -0.02063 (0) |
| 60s | Solver only | 251-500 | 61 | -0.04879 (0) | 0.00115 (0) | 0.01942 (0) | -0.05273 (0) |
| 60s | Solver only | 501-750 | 8 | -0.02260 (0) | 0.00902 (0) | 0.00902 (0) | -0.02464 (0) |
| 60s | Solver only | 751-1000 | 7 | -0.02404 (0) | 0.00580 (0) | 0.00580 (0) | -0.02493 (0) |
| 60s | Total-budget replay | 001-100 | 16 | 0.02363 (0) | 0.00995 (0) | 0.01512 (0) | -0.00004 (0) |
| 60s | Total-budget replay | 101-250 | 59 | -0.01685 (0) | -0.00387 (0) | 0.02165 (0) | -0.02063 (0) |
| 60s | Total-budget replay | 251-500 | 61 | -0.04879 (0) | 0.00115 (0) | 0.01942 (0) | -0.05273 (0) |
| 60s | Total-budget replay | 501-750 | 8 | -0.02260 (0) | 0.00902 (0) | 0.00902 (0) | -0.02464 (0) |
| 60s | Total-budget replay | 751-1000 | 7 | -0.02404 (0) | 0.00580 (0) | 0.00580 (0) | -0.02493 (0) |
