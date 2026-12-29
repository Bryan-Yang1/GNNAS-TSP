# GNN loss objectives on the development validation split

Each row is the best checkpoint for a registered 30-epoch run at model seed 0. The table averages empirical-reference gaps over 353 validation instances and three solver seeds. Checkpoint and objective selection prioritize the count of outcomes without a tour, then the conditional mean gap. These are development results. Rank 1 at each cutoff determines the GNN carried forward to the public evaluation.

| Cutoff | Rank | Objective | Epoch | Failures / 1,059 | Mean gap (%) |
| --- | --- | --- | --- | --- | --- |
| 10s | 1 | `hybrid_Huber_RankNet` | 18 | 0 | 0.00215855 |
| 10s | 2 | `hybrid_MSE_RankNet` | 27 | 0 | 0.00219338 |
| 10s | 3 | `cost_MAE` | 26 | 0 | 0.00226937 |
| 10s | 4 | `hybrid_Huber_ListNet` | 7 | 0 | 0.00227327 |
| 10s | 5 | `rank_LambdaRank` | 18 | 0 | 0.00229837 |
| 10s | 6 | `hybrid_MAE_LambdaRank` | 16 | 0 | 0.00230790 |
| 10s | 7 | `hybrid_MAE_RankNet` | 18 | 0 | 0.00230917 |
| 10s | 8 | `cost_Huber` | 3 | 0 | 0.00233074 |
| 10s | 9 | `cost_MSE` | 5 | 0 | 0.00233074 |
| 10s | 10 | `hybrid_Huber_LambdaRank` | 3 | 0 | 0.00233074 |
| 10s | 11 | `hybrid_MAE_ListNet` | 1 | 0 | 0.00233074 |
| 10s | 12 | `hybrid_MSE_LambdaRank` | 1 | 0 | 0.00233074 |
| 10s | 13 | `hybrid_MSE_ListNet` | 15 | 0 | 0.00233074 |
| 10s | 14 | `rank_ListNet` | 3 | 0 | 0.00233074 |
| 10s | 15 | `rank_RankNet` | 1 | 0 | 0.00233074 |
| 60s | 1 | `cost_Huber` | 20 | 0 | 0.00120220 |
| 60s | 2 | `hybrid_MAE_ListNet` | 17 | 0 | 0.00123206 |
| 60s | 3 | `hybrid_MSE_LambdaRank` | 10 | 0 | 0.00124253 |
| 60s | 4 | `hybrid_Huber_RankNet` | 8 | 0 | 0.00125285 |
| 60s | 5 | `rank_ListNet` | 19 | 0 | 0.00125759 |
| 60s | 6 | `cost_MSE` | 13 | 0 | 0.00125966 |
| 60s | 7 | `hybrid_MAE_RankNet` | 18 | 0 | 0.00126873 |
| 60s | 8 | `hybrid_Huber_LambdaRank` | 13 | 0 | 0.00128045 |
| 60s | 9 | `rank_RankNet` | 17 | 0 | 0.00128833 |
| 60s | 10 | `hybrid_Huber_ListNet` | 13 | 0 | 0.00128880 |
| 60s | 11 | `hybrid_MAE_LambdaRank` | 17 | 0 | 0.00129277 |
| 60s | 12 | `cost_MAE` | 16 | 0 | 0.00129306 |
| 60s | 13 | `hybrid_MSE_ListNet` | 16 | 0 | 0.00129471 |
| 60s | 14 | `rank_LambdaRank` | 14 | 0 | 0.00129555 |
| 60s | 15 | `hybrid_MSE_RankNet` | 2 | 0 | 0.00130447 |
