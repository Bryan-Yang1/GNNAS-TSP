# Frozen evaluation protocol v1

Frozen on 2026-11-05. Machine-readable rules: `protocol.json`; integrity checks: `lock.json`.
Copy this directory unchanged to the server. Do not regenerate or edit the split files there.

## Population and split

Only audited instances with at most 1,000 nodes are eligible. Source-separated split:
**1,400 synthetic training / 353 synthetic validation / 151 public evaluation**.
The 151 public instances comprise TNM 118, TSPLIB 18, VLSI 15.
Keep all tied/easy cases and missing-incumbent cases; the prior raw-audit exclusions remain logged.
The same IDs apply to every method, seed, and budget. Solver order is CLK, EAX, LKH, MAOS, CONCORDE.

| Synthetic family | Training | Validation |
|---|---:|---:|
| NETGEN | 169 | 43 |
| NETGENM | 240 | 60 |
| RUE | 915 | 231 |
| TSPGEN | 76 | 19 |

Validation uses family × size strata (≤100, 101–250, 251–500, 501–750, 751–1,000),
largest-remainder allocation of 353 slots, then sorted IDs/strata shuffled with seed 20261105.
No solver outcome enters this allocation. No exact geometry-hash duplicates were found;
near duplicates or generator-related siblings are not ruled out.
Public instances are smaller: 136/151 ≤500 nodes versus 485/1,753 synthetic instances.
Report family and size breakdowns. The public set was used historically and is **retrospective**,
not a new blind holdout; `historical_public_membership.csv` records manifest membership,
which by itself does not prove fitting. Preserve all historical artifacts separately.

## References and raw metrics

Development references are the lowest usable cost in any of the five full-run traces for
each synthetic instance. These are **empirical best-observed costs**, not verified BKS,
optimal tours, or tour-feasibility certificates. Long-run costs are labels for development
evaluation only and must never become input features.

Primary gap is `100*(raw selected cost-reference)/reference`; selection is argmin predicted
score, with exact score ties broken by fixed solver order. Evaluate raw costs, never z-scores
or imputed training penalties. Missing selected incumbent is a failure; report its rate and
leave the unconditional mean gap undefined. Conditional gap, median, p90, cost-only tied
rank, and `100*(selected cost-same-budget VBS cost)/reference` are secondary diagnostics.
Preserve negative BKS gaps and flag improvements; an undercut verified optimum blocks scoring
until investigated. A readable trace does not by itself certify a feasible Hamiltonian tour.

Final test requires a separate, completed reference CSV covering all 151 IDs with positive
integer costs, matching distance convention, verified status, optimum/BKS kind, source, and
verification method. Copy `final_references_template.csv` elsewhere and fill that copy.
**Do not edit the frozen template or call empirical costs BKS.** Automated checks enforce
table completeness/provenance fields; the researcher must verify the supplied evidence.

## Training and selection

Core budgets: **10s and 60s**, separate models. 2s is supplementary because startup dominates.
Training seeds: **0, 1, 2**, separate from the split seed. Keep every seed; no best-seed choice.
Use `candidates.json`: three cost losses, three ranking losses, nine 50:50 hybrids = 15
configurations × 2 budgets × 3 seeds = 90 development runs. Epochs (30), hidden dimension
(128), graph depth (3), MLP depth (2), lr (0.001), decay (÷1.2 every five epochs), batch size
(1), dense graph and other base choices are inherited settings, not newly tuned optima.
Existing LambdaRank is a true-rank-position-weighted surrogate; its loss audit remains Step 5.

Choose each run's checkpoint by validation selected-incumbent **failure count first**, then
conditional mean empirical-reference gap; keep earliest epoch on exact tie. Native loss values
are logs, not comparable selection metrics. Choose configuration separately per budget by
mean validation failure count over all three seeds, then mean conditional gap, with candidate
ID resolving exact ties. Freeze winners before public evaluation, and evaluate all three
checkpoints. Train SBS on the 1,400 training rows only (`training_sbs.json`), never test rows.
Development-only amendments need a versioned registry and complete provenance before final
evaluation. New solver configurations require new traces/labels and a new protocol version.

## Timing, PAR10, statistics

Development replays historical solver-only deadlines. Step 7 will measure model-only and
end-to-end overhead (input, graph/features, transfers, forward, argmin), median/p95 by size,
including device synchronization, warmup/repetition and hardware/software details. Practical
total-budget quality uses solver allowance `max(0,T-selection overhead)`. If historical solver
clocks and the new inference machine are not comparable, rerun solvers or explicitly label
mixed-clock subtraction an approximate replay. This protocol does not certify those clocks.

Complementary PAR10 is gated on verified references and valid time-to-target semantics:
target integer cost ≤ reference (tolerance zero), first timed hit, no hit by T → 10T.
Include selection overhead for comparable end-to-end clocks. Reaching the target is distinct
from proving optimality. PQR10 is deferred because there are no repeated solver runs;
three training seeds do not supply solver repetitions.

Prespecified main comparisons: validation-selected GNN versus train-selected SBS at each
of 10s and 60s, two-sided paired inference with Holm correction over the two endpoints.
Use the mean three-seed outcome per instance for paired gap analysis (151 units, not 453),
report seed variability separately. Use a 95% paired-instance bootstrap CI (10,000 draws)
and paired sign-flip test of mean differences (100,000 draws, plus-one p estimate), seed
20261105. Gap-only inference requires complete incumbent coverage; otherwise report failure
comparisons and explicitly conditional gap analysis. Family/size, other objectives, ties,
selection frequencies, and VBS headroom are secondary; they cannot select a new primary winner.

## Remaining gates

This step freezes the split and development evaluation rules. It does **not** assert that
solver configuration provenance (Step 4), loss audit/server smoke training (Step 5), baselines
(Step 6), timing (Step 7), verified references, or final evaluation are complete.
No revised model training or public test evaluation was performed when freezing this protocol.
See the project `EVALUATION_PROTOCOL_USAGE.md` for server commands.
