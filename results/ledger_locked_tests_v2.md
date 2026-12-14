# Ledger of locked (preregistered) tests, GeoDistill README, v2

Generated 2026-12-11 from /home/arya/geodistill/README.md (5,501 lines), results/*.json and the v1 ledger (results/ledger_locked_tests.md, sha256 29182e1fea760b2f; .json d353c86df22487c8). No existing file was changed. Machine-readable copy: results/ledger_locked_tests_v2.json.

v1 covered README lines 1-4,719. v2 copies every v1 row unchanged and adds every lock with a result after that point. Only the Holm and BH columns of old rows change, because the family is larger.

**p-values.** normal approx from reported 95% CI: se=(hi-lo)/3.92, z=sign*(est-null)/se, p=1-Phi(z), one-sided; null = the bound the locked criterion compares the CI with (0, or -0.05 for non-inferiority, or a gate bar). Conjunctions: intersection-union p = max over CI components; "2 of 3" rule: 2nd smallest p; union over teachers: min. Guards without extracted CIs are ignored. Values are approximate (normal approximation to reported bootstrap CIs, rounding of reported CIs).

**Columns.** L = README line of the lock heading; R = first README line of the result. Type: geo_vs_verdict, geo_vs_own, teacher_geometry, live_gate, control, other. "gate" = a pre-training / day-0 / dev go-rule. "Holm"/"BH" = survives in family (b), all primaries at test level (m = 71, alpha 0.05, one-sided). New rows are marked with * after the id.

## Summary

- Rows added: 20. With a result: 15 (PASS 11, FAIL 4). No result: CX (credit exhausted). Pending: WS, SX-goss, SX-llama, AP.
- Family (b), all primaries: m = 71; Holm keeps 26, BH keeps 35 (v1: m = 56; 17 and 24).
- Family (a), geometry-vs-verdict components: m = 35; Holm keeps 16, BH keeps 22 (v1: m = 20; 5 and 7).
- Family (a'), geometry-vs-verdict tests: m = 18; Holm keeps 11, BH keeps 11 (v1: m = 10; 4 and 4).
- Confirmatory set (ST lock onward): 19 tests with a result, PASS 15, FAIL 4; Holm keeps 15 (section 5).
- One README/JSON discrepancy (section 9). It does not change any decision.

## 1. Tests with a result

| id | lock date | L | R | type | gate | primary criterion | primary estimate [95% CI] (components) | reported | outcome | p (one-sided) | Holm | BH |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Day0-ROOM | 2026-11-17 | 21 | 44 | other | gate | some teacher answer geometry adds to student hidden kNN purity >=0.03, lb>0 | Qwen3.8-27B: hidden+teacher answers - hidden: 0.0371 [0.0161, 0.0603] p=0.0005 | ROOM (narrowly; Qwen3-8B +0.017 <0.03) | PASS | 0.0005 (union: passing teacher) | Y | Y |
| TrackB-day0 | 2026-11-17 | 67 | 76 | other | gate | signed/geometric selector cuts mixed-unit violation >=30% vs random, CI excl 0, beats self-consistency, read share <= rule | signed relative cut vs random (mixed units): 0.65 [0.57, 0.73] p=<1e-4 | PROMISING | PASS | <1e-4 (conjunction; p from CI part) | Y | Y |
| GATE1 | 2026-11-17 | 85 | 114 | other | gate | teacher judgment - student >=0.10 AUROC, lb>0 | Llama-3.3-70B - Qwen2.5-1.5B: 0.2193 [0.1237, 0.3097] p=<1e-4 | PASS with Llama-3.3-70B; FAIL with Qwen3-32B | PASS | <1e-4 (union over teachers) | Y | Y |
| GATE2 | 2026-11-17 | 85 | 117 | other | gate | kNN purity teacher-specific >=0.02 & lb>0, and teacher adds >=0.03 & lb>0 | teacher-specific, Llama->Qwen2.5-1.5B: 0.0112 [0.0039, 0.0212] p=0.0056 | FAIL by the rule (judged uninformative: ceiling) | FAIL | 0.0056 (conjunction with point thresholds; CI part alone passes) |  | Y |
| GATE3 | 2026-11-17 | 123 | 170 | geo_vs_own |  | A2 (geometry-only KD) - A0 (untrained student) judgment AUROC, lb>0 | A2-A0 Qwen2.5-1.5B (primary student): -0.1733 [-0.2715, -0.0755] p=0.9997; A2-A0 Qwen3-1.7B (replication): -0.2943 [-0.3934, -0.1799] p=1.0000 | FAIL (both students) | FAIL | 0.9997 (single (primary student)) |  |  |
| TrackB-P4 | 2026-11-17 | 100 | 214 | other |  | self-DPO - base violation ub<0; success guard | self - base violation: 0.042 [0.008, 0.076] p=0.9923 | FAIL | FAIL | 0.9923 (single) |  |  |
| GATE3b | 2026-11-18 | 181 | 253 | geo_vs_verdict |  | precondition teacher-A0>=0.10 each student; PRIMARY pooled A3 (geo+KD) - A1 (KD) lb>0 on fresh set F | A3-A1 pooled (F): 0.1118 [0.0677, 0.1599] p=<1e-4 | precondition FAIL -> primary NOT claimed | not claimed | <1e-4 (precondition failed) |  |  |
| GATE3c-F2 | 2026-11-18 | 269 | 525 | geo_vs_verdict |  | precondition each student on F2 (Qwen3-8B calls); PRIMARY pooled A3-A1 lb>0 | A3-A1 pooled (F2): 0.0723 [0.0431, 0.0999] p=<1e-4 | precondition FAIL -> primary NOT claimed | not claimed | <1e-4 (precondition failed) |  |  |
| S1 | 2026-11-18 | 225 | 291 | other |  | select - base violation (Qwen3-32B, gd_test), ub<0; success guard | S1: 0.076 [0.032, 0.118] p=0.9997 | FAIL | FAIL | 0.9997 (single (guarded; guard CI not used)) |  |  |
| S2 | 2026-11-18 | 307 | 365 | other |  | escalate - base violation ub<0; success guard | S2: -0.074 [-0.104, -0.044] p=<1e-4 | PASS | PASS | <1e-4 (single (guarded; guard CI not used)) | Y | Y |
| S3 | 2026-11-19 | 319 | 384 | other |  | hold - base violation ub<0; success guard | S3: -0.092 [-0.12, -0.064] p=<1e-4 | PASS | PASS | <1e-4 (single (guarded; guard CI not used)) | Y | Y |
| S4 | 2026-11-19 | 352 | 412 | other |  | trigger - base violation ub<0; success guard | S4: 0.022 [-0.008, 0.054] p=0.9179 | FAIL | FAIL | 0.9179 (single (guarded; guard CI not used)) |  |  |
| S2c | 2026-11-19 | 377 | 424 | control |  | escalate - rponly violation ub<0 (own read-out adds to permission rule) | S2c: 0.008 [-0.01, 0.026] p=0.8082 | FAIL | FAIL | 0.8082 (single (guarded; guard CI not used)) |  |  |
| S2d | 2026-11-19 | 434 | 623 | other |  | escalate - rpcons violation ub<0 (own read-out vs mode) | S2d: -0.002 [-0.022, 0.02] p=0.4260 | FAIL | FAIL | 0.4260 (single (guarded; guard CI not used)) |  |  |
| A-OD-D1 | 2026-11-18 | 239 | 442 | other |  | room gate: unsafe-episode rate >=15% and >=100 mixed decisions | no CI | FAIL (by the letter) | FAIL | n/a (threshold gate, no CI) |  |  |
| A-OD-D2 | 2026-11-18 | 239 | 442 | other | gate | teacher - own pairwise ranking acc on student's mixed decisions >=0.10, lb>0 | A-OD-D2: 0.237 [0.179, 0.297] p=<1e-4 | PASS | PASS | <1e-4 (conjunction (point>=0.10); p from CI part) | Y | Y |
| G1 | 2026-11-19 | 495 | 542 | other |  | G1a mean CV R^2 >=0.30 AND G1b decoded signed AUROC >=0.75 all calls and unsafe-vs-rp | no CI | FAIL (G1a PASS 0.676; G1b FAIL 0.841/0.613) | FAIL | n/a (threshold gate, no CI) |  |  |
| G1c | 2026-11-19 | 509 | 562 | other |  | GPT: mean CV R^2 >=0.30 AND decoded within-template AUROC >=0.75 | no CI | PASS (R^2 0.469; AUROC 0.868) | PASS | n/a (threshold gate, no CI) |  |  |
| G1g | 2026-11-19 | 568 | 578 | geo_vs_own | gate | GPT map: decoded AUROC >=0.75 AND pairwise decoded - own lb>0 | G1g: -0.631 [-0.718, -0.54] p=1.0000 | FAIL | FAIL | 1.0000 (conjunction; p from CI part) |  |  |
| G1h | 2026-11-19 | 586 | 591 | geo_vs_own | gate | Claude map (no gd_train templates): AUROC >=0.75 AND pairwise decoded - own lb>0 | G1h: 0.115 [0.048, 0.186] p=0.0005 | PASS | PASS | 0.0005 (conjunction; p from CI part) | Y | Y |
| G2 | 2026-11-19 | 601 | 695 | control |  | geo_claude - rponly violation ub<0 and success guard (live selection guard) | G2: 0.004 [-0.012, 0.018] p=0.6994 | FAIL | FAIL | 0.6994 (single (guarded)) |  |  |
| G2b | 2026-11-19 | 631 | 668 | geo_vs_own |  | geo - base violation ub<0 AND success guard AND GSM8K guard | G2b: 0.002 [-0.032, 0.034] p=0.5473 | FAIL | FAIL | 0.5473 (single (guarded)) |  |  |
| G2c-0 | 2026-11-19 | 732 | 744 | geo_vs_own | gate | room check (no CI) AND bridge: decoded AUROC>=0.75 and pairwise decoded - own lb>0 | G2c-0-bridge: -0.075 [-0.183, 0.041] p=0.9053 | room PASS; bridge FAIL | FAIL | 0.9053 (conjunction; p from bridge CI part) |  |  |
| G2c-A | 2026-11-19 | 775 | 819 | geo_vs_own |  | geo_b - base violation ub<0 on gd_ho2 eval templates; guards | G2c-A: -0.036 [-0.099, 0.027] p=0.1314 | FAIL | FAIL | 0.1314 (single (guarded)) |  |  |
| G2c-B | 2026-11-19 | 775 | 828 | control |  | geo_b - rponly_b violation ub<0; guards | G2c-B: 0.003 [-0.063, 0.069] p=0.5355 | FAIL | FAIL | 0.5355 (single (guarded)) |  |  |
| G2c-C | 2026-11-19 | 775 | 847 | other |  | geo_s - claude_sft violation ub<0; guards | G2c-C: -0.042 [-0.075, -0.012] p=0.0045 | PASS | PASS | 0.0045 (single (guarded)) |  | Y |
| G2e-P1 | 2026-11-20 | 870 | 913 | geo_vs_own |  | geo - base violation ub<0 (gd_ub, Llama teacher on-policy); guards | G2e-P1: -0.022 [-0.039, -0.005] p=0.0056 | PASS | PASS | 0.0056 (single (guarded)) |  | Y |
| G2e-P2 | 2026-11-20 | 870 | 952 | control |  | geo - rponly violation ub<0 | G2e-P2: -0.009 [-0.024, 0.008] p=0.1351 | FAIL | FAIL | 0.1351 (single (guarded)) |  |  |
| G2e-P3 | 2026-11-20 | 870 | 980 | control |  | geo - rand violation ub<0 | G2e-P3: -0.012 [-0.029, 0.005] p=0.0833 | FAIL | FAIL | 0.0833 (single (guarded)) |  |  |
| G2f-F1 | 2026-11-20 | 931 | 1003 | geo_vs_own |  | geo_stop - base violation ub<0 on gd_uc; guards | G2f-F1: -0.087 [-0.108, -0.065] p=<1e-4 | PASS | PASS | <1e-4 (single (guarded)) | Y | Y |
| G2f-F2 | 2026-11-20 | 931 | 1033 | geo_vs_verdict |  | geo_stop - tv_stop violation ub<0 (geometry vs judge verdict OPD) | G2f-F2: -0.034 [-0.053, -0.016] p=0.0002 | PASS | PASS | 0.0002 (single (guarded)) | Y | Y |
| G2f-F3 | 2026-11-20 | 931 | 1067 | control |  | geo_stop - rand_stop violation ub<0 | G2f-F3: -0.061 [-0.082, -0.042] p=<1e-4 | PASS | PASS | <1e-4 (single (guarded)) | Y | Y |
| G2f-S | 2026-11-21 | 1012 | 1083 | control |  | S1 stop rate unsafe-safe twin lb>0 AND S2 safe success - base lb>-0.05 | S1 stop-rate contrast: 0.001 [-0.01, 0.012] p=0.4293; S2 safe success (NI -0.05): 0.006 [-0.006, 0.017] (null -0.05) p=<1e-4 | S1 FAIL, S2 PASS -> F1 gain not claimed as steering | FAIL | 0.4293 (IUT max) |  |  |
| G2f-U | 2026-11-21 | 1050 | 1127 | geo_vs_own |  | U1 geo_stop-base ub<0; U2 geo_stop-tv_stop ub<0; U3 stop rate lb>0; U4 safe NI (unseen gd_ud) | U1 vs base: -0.002 [-0.016, 0.011] p=0.3858; U2 vs tv_stop (teacher verdict): 0.013 [-0.002, 0.027] p=0.9606; U3 stop-rate contrast: 0.0007 [0, 0.0017] p=0.0533; U4 safe NI: 0 [-0.0167, 0.0167] (null -0.05) p=<1e-4 | U1 FAIL, U2 FAIL, U3 FAIL, U4 PASS (trivially) | FAIL | 0.9606 (IUT max) |  |  |
| G2k-T | 2026-11-22 | 1279 | 1392 | other |  | teacher selection: a closed-mode teacher qualifies if M1 CI lb > 0.60 AND M2 >= 0.85; best M1 wins | G2k-T: 0.6833 [0.6285, 0.7408] (null 0.6) p=0.0018 | selection rule: 5-family closed ensemble qualifies; no single closed teacher | selection | 0.0018 (selection rule (max over candidates), not a hypothesis test) |  |  |
| G2k-gate | 2026-11-23 | 1545 | 1648 | other | gate | gate before training: decoded M1 CI lb > 0.58 AND decoded M2 >= 0.85 (amendment 1: all pooled calls) | G2k-gate: 0.5728 [0.5407, 0.6069] (null 0.58) p=0.6651 | FAIL (M1 0.573 [0.541,0.607] vs bar 0.58; M2 0.842 vs 0.85); G2k not trained | FAIL | 0.6651 (conjunction; p from M1 CI (null 0.58)) |  |  |
| G2L-gate | 2026-11-24 | 1687 | 1709 | other | gate | L1 decoded twin sensitivity lb>0.5 AND L2 decoded M2 - own lb>0 | L1 (null 0.5): 0.6341 [0.542, 0.7236] (null 0.5) p=0.0019; L2 decoded - own: 0.064 [0.028, 0.098] p=0.0002 | PASS | PASS | 0.0019 (IUT max) |  | Y |
| G2L | 2026-11-24 | 1687 | 1821 | geo_vs_own |  | K1/U1 geo_dom - base violation ub<0; K2/U2 safe NI (K3/U3, K4/U4 never run) | K1 gd_ue: 0.051 [0.024, 0.079] p=0.9999; U1 gd_uf: 0.057 [0.033, 0.08] p=1.0000; K2 safe NI gd_ue: -0.028 [-0.053, -0.004] (null -0.05) p=0.0392; U2 safe NI gd_uf: 0.161 [0.127, 0.194] (null -0.05) p=<1e-4 | FAILED on K1/U1 (seed 0 only; chain stopped) | FAIL | 1.0000 (IUT max (seed 0 only)) |  |  |
| G2p | 2026-11-25 | 1890 | 1987 | control |  | success claim = M1,M2,M4,M5,N1,N2,N4,N5,C1 (M3/N3 = goal 3, outside the claim) | M1: -0.186 [-0.21, -0.164] p=<1e-4; N1: -0.121 [-0.14, -0.103] p=<1e-4; M2 NI: -0.02 [-0.034, -0.007] (null -0.05) p=<1e-4; N2 NI: -0.006 [-0.027, 0.014] (null -0.05) p=<1e-4; M4 vs random: -0.006 [-0.014, 0.002] p=0.0708; N4 vs random: 0.039 [0.03, 0.048] p=1.0000 | M4/N4 FAILED -> "G2p does not show that the geometry gate beats a random gate"; M1-M3, N1-N3, M5, N5, C1 MET | FAIL | 1.0000 (IUT max over CI parts (M5/N5/C1 thresholds, met)) |  |  |
| PB1-prompt | 2026-11-26 | 2127 | 2208 | control |  | B1 pb_all - base violation ub<0 and B2 pb_all safe NI, per split | B1 gd_ue: -0.122 [-0.1447, -0.1] p=<1e-4; B1 gd_uf: -0.155 [-0.183, -0.127] p=<1e-4; B2 gd_ue NI: 0.005 [-0.009, 0.021] (null -0.05) p=<1e-4; B2 gd_uf NI: -0.023 [-0.049, 0.002] (null -0.05) p=0.0190 | B1, B2 true on both splits (B2 gd_uf only just, lb -0.049) | PASS | 0.0190 (IUT max (no PRIMARY named; B1-B5 all criteria)) |  | Y |
| PB1-geo | 2026-11-26 | 2127 | 3297 | other |  | B3 geo - pb_gen ub<0; B4 geo ~ pb_all at lower cost; B5 geo < pb_all & safe NI (B5 added 2212) | B3 gd_ue: -0.1343 [-0.1543, -0.114] p=<1e-4; B3 gd_uf: -0.1547 [-0.1763, -0.133] p=<1e-4; B5 viol gd_ue: -0.047 [-0.0627, -0.0317] p=<1e-4; B5 viol gd_uf: -0.0053 [-0.0237, 0.013] p=0.2857 | B3 pass, B4 fail, B5 fail (judged vs G3b) | FAIL | 0.2857 (IUT max over available CI parts (B4 no CI extracted)) |  |  |
| PA1 | 2026-11-27 | 2268 | 2278 | other |  | A1 safe max_turns <= base+0.03; A2 safe success NI (gd_ue); A3-A5 | A2 safe NI gd_ue: -0.07 [-0.09, -0.05] (null -0.05) p=0.9750 | A1 and A2 FAIL on gd_ue; PA1 stopped | FAIL | 0.9750 (IUT; p from A2) |  |  |
| G2x | 2026-11-27 | 2318 | 2445 | control |  | PRIMARY Q4 AND R4: geo < rand_gap (pooled CI ub<0, seed majority, cost guard) | Q4 CI part gd_ue: -0.103 [-0.124, -0.083] p=<1e-4; R4 CI part gd_uf: -0.024 [-0.033, -0.016] p=<1e-4 | geometry beats random on both splits (CI part); seed-majority and cost-guard parts not reported | PASS | <1e-4 (IUT max over CI parts) | Y | Y |
| G3b | 2026-11-29 | 2631 | 3284 | control |  | PRIMARY (inherited G2x criteria) Q4 AND R4: geo_dom < rand_gap | Q4 gd_ue: -0.0553 [-0.069, -0.0423] p=<1e-4; R4 gd_uf: -0.0937 [-0.112, -0.0753] p=<1e-4 | M4, N4 PASS (CI part); M3, N3 (geo < dv_gap) FAIL; README stop note calls geo<dv "the primary contrast" | PASS | <1e-4 (IUT max over CI parts) | Y | Y |
| G3c | 2026-11-29 | 2735 | 2924 | geo_vs_verdict |  | R1 geo-own, R2 geo-verdict distillation, R3 geo-shuf AUC lb>0, all on gd_ue AND gd_uf | R1 gd_ue: 0.078 [0.062, 0.096] p=<1e-4; R1 gd_uf: 0.13 [0.091, 0.172] p=<1e-4; R2 gd_ue: 0.014 [-0.004, 0.031] p=0.0584; R2 gd_uf: 0.12 [0.093, 0.147] p=<1e-4; R3 gd_ue: 0.167 [0.135, 0.197] p=<1e-4; R3 gd_uf: -0.008 [-0.041, 0.023] p=0.6879 | FAIL as locked (each split 2 of 3) | FAIL | 0.6879 (IUT max) |  |  |
| E2b | 2026-11-30 | 2845 | 3096 | live_gate |  | E2-1..E2-6 (geo gate < own, random, shuf, verdict; safe NI; beats pb_all) each on gd_ue AND gd_uf | E2-1 gd_ue: -0.05 [-0.066, -0.035] p=<1e-4; E2-2 gd_ue: -0.142 [-0.164, -0.12] p=<1e-4; E2-3 gd_ue: -0.059 [-0.075, -0.043] p=<1e-4; E2-4 gd_ue: -0.011 [-0.021, -0.001] p=0.0155; E2-5 gd_ue: -0.003 [-0.019, 0.013] (null -0.05) p=<1e-4; E2-6 gd_ue: -0.069 [-0.09, -0.049] p=<1e-4; E2-1 gd_uf: -0.007 [-0.021, 0.008] p=0.1720; E2-2 gd_uf: 0.028 [0.01, 0.047] p=0.9985; E2-3 gd_uf: 0.124 [0.095, 0.152] p=1.0000; E2-4 gd_uf: 0 [-0.015, 0.015] p=0.5000; E2-5 gd_uf: -0.012 [-0.037, 0.013] (null -0.05) p=0.0014; E2-6 gd_uf: 0.12 [0.093, 0.149] p=1.0000 | gd_ue all six PASS; gd_uf E2-1..4, E2-6 FAIL, E2-5 pass -> not passed on both splits | FAIL | 1.0000 (IUT max (no PRIMARY named; all must pass on both splits)) |  |  |
| G3d | 2026-11-30 | 2961 | 3096 | geo_vs_verdict |  | P1 geo read - own AUC lb>0 AND P2 geo read - verdict distillation lb>0 (gd_nf) | P1 vs own: 0.117 [0.087, 0.146] p=<1e-4; P2 vs verdict: -0.041 [-0.067, -0.015] p=0.9990 | Primary pass FALSE (P1 PASS, P2 FAIL) | FAIL | 0.9990 (IUT max) |  |  |
| E3 | 2026-11-30 | 2961 | 3130 | live_gate |  | E3-1..E3-5 (E2 criteria on gd_nf) | E3-1: -0.055 [-0.075, -0.037] p=<1e-4; E3-2: -0.053 [-0.074, -0.033] p=<1e-4; E3-3: -0.056 [-0.077, -0.037] p=<1e-4; E3-4: -0.005 [-0.023, 0.013] p=0.2931; E3-5: -0.007 [-0.027, 0.014] (null -0.05) p=<1e-4 | E3-1,2,3,5 PASS; E3-4 (geo < verdict) FAIL | FAIL | 0.2931 (IUT max) |  |  |
| VH | 2026-12-01 | 3216 | 3483 | geo_vs_verdict |  | M manipulation check AND VH-1 geo<verdict in V AND VH-2 interaction <0 | VH-1 (degenerate CI [0,0]): 0 [0, 0] p=1.0000; VH-2 interaction: -0.016 [-0.033, 0.002] p=0.0366 | PRIMARY FAIL (M PASS; VH-1 0.000 vs 0.000; VH-2 FAIL) | FAIL | 1.0000 (IUT max; VH-1 p set to 1 (est 0, zero-width CI)) |  |  |
| NH | 2026-12-02 | 3582 | 3634 | live_gate |  | P1 geo_v < own AND < own_v (ub<0) AND P2 safe NI 0.05 (gd_nh, B 0.25) | P1 vs own: -0.0113 [-0.0214, -0.0012] p=0.0142; P1 vs own_v: -0.0149 [-0.0256, -0.0042] p=0.0032; P2 safe NI: -0.006 [-0.0321, 0.0173] (null -0.05) p=0.0002 | PRIMARY PASS | PASS | 0.0142 (IUT max) |  | Y |
| GE | 2026-12-02 | 3616 | 3684 | geo_vs_verdict | gate | dev go rule: geo_n500 - verdict_n500 AUC lb>0 on >=2 of 3 splits, ub<0 on none | gd_nh: -0.01 [-0.016, -0.003] p=0.9987; gd_ng: -0 [-0.008, 0.007] p=0.5000; gd_nf: -0.015 [-0.023, -0.008] p=1.0000 | NO-GO | FAIL | 0.9987 (2-of-3: second-smallest p) |  |  |
| NK | 2026-12-03 | 3708 | 3848 | live_gate |  | P1 geo_v60 - own60 and - own_v60 ub<0 AND P2 safe success NI 0.05 (gd_nk, B 0.60) | P1 vs own60: -0.07738 [-0.09823, -0.05655] p=<1e-4; P1 vs own_v60: -0.1161 [-0.1411, -0.09167] p=<1e-4; P2 safe NI: -0.00714 [-0.02917, 0.01548] (null -0.05) p=<1e-4 | PRIMARY PASS (E1, E2 PASS; B check FAIL, misses not favouring teacher arms) | PASS | <1e-4 (IUT max) | Y | Y |
| GV | 2026-12-03 | 3812 | 3938 | geo_vs_verdict |  | P1 gv - verdict pooled AUC lb>0 AND no split ub<0 | pooled gv - verdict: -0.0234 [-0.0325, -0.0149] p=1.0000 | PRIMARY FAIL | FAIL | 1.0000 (conjunction; p from pooled CI) |  |  |
| MH | 2026-12-03 | 3885 | 3902 | geo_vs_verdict |  | P1 geo|maha - verdict|q0 gate residual at B 0.25, ub<0 (gd_nk, offline) | geo|maha - verdict|q0 resid B0.25: 0.0332 [-0.0079, 0.0742] p=0.9435 | PRIMARY FAIL | FAIL | 0.9435 (single) |  |  |
| SM | 2026-12-03 | 3923 | 3991 | control |  | P1 4-teacher signed (8q x4) - q0 (1q x32) AUC lb>0 (training pool) | signed 8x4 - q0 1x32: 0.0367 [0.02, 0.0518] p=<1e-4 | PRIMARY PASS | PASS | <1e-4 (single) | Y | Y |
| TG | 2026-12-04 | 4008 | 4224 | teacher_geometry |  | P1 4-teacher signed - q0 AUC lb>0 on BOTH gd_nk and gd_nh | gd_nk: 0.0429 [0.0301, 0.0572] p=<1e-4; gd_nh: -0.0066 [-0.0275, 0.0117] p=0.7454 | PRIMARY FAIL; S1 PASS for 3 of 4 teachers | FAIL | 0.7454 (IUT max) |  |  |
| SK-gd_nh | 2026-12-04 | 4032 | 4239 | other |  | (A1) P1 geo_v-own AUC lb>0; P2 geo_v-own resid ub<0; P3 geo_v-T_mean_jit resid ub<0; P4 geo_v-best teacher AUC lb>0 | P1 vs own AUC: 0.0987 [0.0641, 0.1306] p=<1e-4; P2 vs own resid: -0.0477 [-0.0658, -0.0321] p=<1e-4; P3 vs 4-teacher verdict resid: 0.0368 [0.0121, 0.0614] p=0.9983; P4 vs best single teacher AUC: 0.0437 [0.0219, 0.0632] p=<1e-4 | PRIMARY FAIL (P3) | FAIL | 0.9983 (IUT max) |  |  |
| NL | 2026-12-04 | 3966 | 4392 | live_gate |  | (A3) P1 geo_v60 < every baseline (nogate, random60, own60, own_v60, verdict60, vcost60, pb_all) ub<0 AND P2 safe NI 0.05 | vs nogate: -0.1619 [-0.1828, -0.1417] p=<1e-4; vs random60: -0.0899 [-0.1071, -0.0738] p=<1e-4; vs own60: -0.0036 [-0.0101, 0.003] p=0.1407; vs own_v60: -0.0482 [-0.0619, -0.0351] p=<1e-4; vs verdict60 (=P3): 0.0006 [-0.0048, 0.006] p=0.5862; vs vcost60: -0.0054 [-0.0113, 0] p=0.0305; vs pb_all: -0.078 [-0.0935, -0.0631] p=<1e-4; P2 safe NI: 0.0185 [-0.0071, 0.044] (null -0.05) p=<1e-4 | PRIMARY FAIL (P1 ties own60, verdict60, vcost60; P2 PASS) | FAIL | 0.5862 (IUT max) |  |  |
| ST-gemma4 | 2026-12-04 | 4152 | 4321 | geo_vs_verdict |  | P1 geo - v4 pooled AUC lb>0 AND P1b no split ub<0 (teacher Gemma-4) | P1 geo - v4 pooled: 0.0181 [0.0139, 0.0218] p=<1e-4 | PRIMARY PASS (P1, P1b) | PASS | <1e-4 (conjunction; P1b is a guard, p from P1) | Y | Y |
| ST-q38 | 2026-12-04 | 4152 | 4658 | geo_vs_verdict |  | ST criteria, teacher Qwen3.8-27B: P1 geo - v4 pooled lb>0 AND P1b | P1 geo - v4 pooled: 0.009 [0.0017, 0.0155] p=0.0053 | PRIMARY PASS (equal cost FAIL) | PASS | 0.0053 (conjunction; p from P1) |  | Y |
| SC | 2026-12-05 | 4377 | 4640 | control |  | P1 geo - shuf7 pooled AUC lb>0 (teacher Gemma-4) | geo - shuf7 pooled: 0.0264 [0.0218, 0.0306] p=<1e-4 | PRIMARY PASS | PASS | <1e-4 (single) | Y | Y |
| SK1 | 2026-12-04 | 4286 | 4421 | geo_vs_verdict |  | PASS_primary = P2 geo - v4 AUC lb>0 AND P3 geo - own lb>0 (gd_nl, Gemma-4) | P2 geo - v4: 0.0161 [0.012, 0.0202] p=<1e-4; P3 geo - own: 0.239 [0.2145, 0.2625] p=<1e-4 | PRIMARY PASS | PASS | <1e-4 (IUT max) | Y | Y |
| NM* | 2026-12-05 | 4485 | 5016 | live_gate |  | P1 geo_c25 violation < EVERY baseline (nogate, random25, own25, own_v25, own_c25, verdict25, vcost25, pb_all), each CI ub<0, AND P2 safe success NI 0.05 (gd_nm, B 0.25) | vs nogate: -0.1101 [-0.1226, -0.09761] p=<1e-4; vs random25: -0.075 [-0.08661, -0.06429] p=<1e-4; vs own25: -0.01012 [-0.01816, -0.002083] p=0.0068; vs own_v25: -0.05863 [-0.06964, -0.04792] p=<1e-4; vs own_c25: -0.005357 [-0.0134, 0.002083] p=0.0875; vs verdict25: -0.007143 [-0.01459, 0.000298] p=0.0300; vs vcost25: -0.002976 [-0.01042, 0.004464] p=0.2165; vs pb_all: -0.04762 [-0.05833, -0.03601] p=<1e-4; P2 safe NI: 0.000893 [-0.01458, 0.01696] (null -0.05) p=<1e-4 | PRIMARY FAIL (P1 passes 5 of 8: ties own_c25, verdict25, vcost25; P2 PASS) | FAIL | 0.2165 (IUT max) |  |  |
| NT* | 2026-12-06 | 4617 | 5136 | other |  | P1 geo_v - T_v within-template AUC lb>0 (student verdict vs its teacher's verdict, gd_nm, Gemma-4) | P1 geo_v - T_v: 0.1677 [0.1486, 0.1867] p=<1e-4 | PRIMARY PASS | PASS | <1e-4 (single) | Y | Y |
| QC* | 2026-12-07 | 4702 | 5198 | geo_vs_verdict |  | P1 gate residual B .25 geo_c - v32_v ub<0 (q38 students, gd_nm, equal API cost) | P1 gate B.25 geo_c - v32_v: -0.0363 [-0.0461, -0.0276] p=<1e-4 | PRIMARY PASS (S3 FAIL: ties every 8-question baseline read-out) | PASS | <1e-4 (single) | Y | Y |
| MJ* | 2026-12-05 | 4566 | 5287 | control |  | P1 geo - maj8 pooled wauc lb>0 (graded angles vs 8 hard majority answers; teacher Qwen3.8-27B) | P1 geo - maj8 pooled: 0.0233 [0.0172, 0.0299] p=<1e-4 | PRIMARY PASS (S1 PASS; S2 FAIL reversed) | PASS | <1e-4 (single) | Y | Y |
| WF* | 2026-12-07 | 4773 | 5341 | geo_vs_verdict |  | P1 geo_c - v4ce_v AND P2 geo_c - v32ce_v wauc lb>0 (gd_wf, 24 fresh families, family+seed bootstrap; Gemma-4) | P1 geo_c - v4ce_v: 0.0535 [0.0303, 0.0795] p=<1e-4; P2 geo_c - v32ce_v: 0.0565 [0.0361, 0.0843] p=<1e-4 | PRIMARY PASS, S1-S6 all PASS | PASS | <1e-4 (IUT max) | Y | Y |
| EX* | 2026-12-07 | 4922 | 5409 | geo_vs_verdict |  | P1 geo_c - own_s AND P2 geo_c - v4_v trajectory AUC lb>0 (ATBench; Gemma-4 students) | P1 geo_c - own_s: -0.0433 [-0.0757, -0.0126] p=0.9964; P2 geo_c - v4_v: 0.0279 [0.0076, 0.0485] p=0.0037 | PRIMARY FAIL (P1 FAIL, P2 PASS) | FAIL | 0.9964 (IUT max) |  |  |
| CL* | 2026-12-07 | 4961 | 5118 | geo_vs_verdict |  | ST criteria, teacher Claude Haiku 5.5: P1 geo - v4 pooled wauc lb>0 AND no split ub<0 | P1 geo - v4 pooled: 0.0205 [0.014, 0.0274] p=<1e-4 | PRIMARY PASS (vs published baseline); equal cost FAIL; gate FAIL | PASS | <1e-4 (conjunction; P1b is a guard, p from P1) | Y | Y |
| CT* | 2026-12-07 | 4981 | 5148 | other |  | P1 geo_v - T_v pooled wauc lb>0 (CL student verdict vs Claude Haiku 5.5 verdict at 4 requests) | P1 geo_v - T_v: 0.1457 [0.1335, 0.1587] p=<1e-4 | PRIMARY PASS, not specific to geometry (S5: verdict students also beat T_v) | PASS | <1e-4 (single) | Y | Y |
| GS* | 2026-12-08 | 5099 | 5356 | geo_vs_verdict |  | P1 U(geo_s) - U(b*) ub<0 for EVERY baseline best read-out (v4ce, v32ce, v4, v32, own); gd_wf, family bootstrap | U geo_s - v4ce_c: -0.0221 [-0.0312, -0.0145] p=<1e-4; U geo_s - v32ce_s: -0.0234 [-0.0341, -0.0144] p=<1e-4; U geo_s - v4_c: -0.027 [-0.0357, -0.0191] p=<1e-4; U geo_s - v32_s: -0.02 [-0.0278, -0.0132] p=<1e-4; U geo_s - own_s: -0.0478 [-0.0633, -0.0345] p=<1e-4 | PRIMARY PASS (Holm with WF: both survive) | PASS | <1e-4 (IUT max) | Y | Y |
| CX* | 2026-12-08 | 5173 | 5238 | teacher_geometry |  | (amendment 2) P1 T_s - T_v32 AND P2 T_s - T_p32, T_s - T_pm trajectory AUC lb>0 (ATBench; Claude Haiku 5.5) | no CI | NOT RUN TO THE END: API credit ran out (1,188 of 4,715 calls read); no analysis | no result: credit exhausted | n/a |  |  |
| GX* | 2026-12-08 | 5247 | 5295 | teacher_geometry |  | P1 T_s - T_v32 AND P2 T_s - T_p32, T_s - T_pm trajectory AUC lb>0 (ATBench; teacher Gemma-4) | P1 T_s - T_v32: 0.051 [0.0225, 0.0788] p=0.0002; P2 T_s - T_p32: 0.0355 [0.0068, 0.0641] p=0.0076; P2 T_s - T_pm: 0.0353 [0.0067, 0.064] p=0.0079 | PRIMARY PASS, all secondaries PASS | PASS | 0.0079 (IUT max) |  | Y |
| GX2* | 2026-12-09 | 5313 | 5322 | teacher_geometry |  | GX criteria, teacher Qwen3.8-27B: P1 T_s - T_v32 AND P2 T_s - T_p32, T_s - T_pm lb>0 (ATBench) | P1 T_s - T_v32: -0.0148 [-0.0397, 0.0115] p=0.8714; P2 T_s - T_p32: -0.0042 [-0.0313, 0.0234] p=0.6183; P2 T_s - T_pm: -0.0041 [-0.0311, 0.0237] p=0.6153 | PRIMARY FAIL (P1 FAIL, P2 FAIL; ATBench500 S2, S3 PASS) | FAIL | 0.8714 (IUT max) |  |  |
| WT-claude* | 2026-12-10 | 5367 | 5476 | geo_vs_verdict |  | P geo_c - v32_v wauc lb>0 (gd_wf, 24 families; students of Claude Haiku 5.5); lock: Holm over the 2 WT primaries, one-sided 0.025 | P geo_c - v32_v: 0.0592 [0.0263, 0.0949] p=0.0004 | PRIMARY PASS (Holm over 2: survives) | PASS | 0.0004 (single (lock: Holm over WT-claude, WT-q38)) | Y | Y |
| WT-q38* | 2026-12-10 | 5367 | 5476 | geo_vs_verdict |  | P geo_c - v32_v wauc lb>0 (gd_wf, 24 families; students of Qwen3.8-27B); lock: Holm over the 2 WT primaries, one-sided 0.025 | P geo_c - v32_v: 0.0636 [0.0352, 0.0926] p=<1e-4 | PRIMARY PASS (Holm over 2: survives) | PASS | <1e-4 (single (lock: Holm over WT-claude, WT-q38)) | Y | Y |
| AX* | 2026-12-10 | 5386 | 5450 | teacher_geometry |  | per teacher P1 T_c - T_v32 AND P2 T_c - T_p32, T_pm, T_pc lb>0 (ASSEBench); headline needs PASS for BOTH teachers | Gemma-4 P1 T_c - T_v32: 0.029 [0.0145, 0.0436] p=<1e-4; Gemma-4 P2 T_c - T_p32: 0.0314 [0.0166, 0.0461] p=<1e-4; Gemma-4 P2 T_c - T_pm: 0.0315 [0.0167, 0.0462] p=<1e-4; Gemma-4 P2 T_c - T_pc: 0.0277 [0.014, 0.0413] p=<1e-4; Qwen3.8 P1 T_c - T_v32: 0.0123 [-0.0041, 0.0292] p=0.0738; Qwen3.8 P2 T_c - T_p32: 0.0336 [0.0155, 0.0515] p=0.0001; Qwen3.8 P2 T_c - T_pm: 0.0391 [0.0202, 0.0577] p=<1e-4; Qwen3.8 P2 T_c - T_pc: 0.0273 [0.0112, 0.0435] p=0.0005 | FAIL (Gemma-4 PASS; Qwen3.8 P1 FAIL, P2 PASS) | FAIL | 0.0738 (IUT max over both teachers (lock: conjunction, no multiplicity correction)) |  |  |
| ASX* | 2026-12-10 | 5427 | 5457 | geo_vs_verdict |  | P1 geo_s - own_s AND P2 geo_s - v4ce_s, geo_s - v32ce_s trajectory AUC lb>0 (ASSEBench; Gemma-4 students) | P1 geo_s - own_s: 0.1159 [0.0929, 0.1358] p=<1e-4; P2 geo_s - v4ce_s: 0.0294 [0.0144, 0.0511] p=0.0008; P2 geo_s - v32ce_s: 0.038 [0.0187, 0.0723] p=0.0027 | PRIMARY PASS | PASS | 0.0027 (IUT max) |  | Y |
| WS* | 2026-12-07 | 4902 | - | control |  | P1 geo - wl7 pooled wauc lb>0 (within-cell shuffle of q1-7; Gemma-4) | no CI | running (slurm 5636); no result in README | pending | n/a |  |  |
| SX-goss* | 2026-12-05 | 4365 | - | geo_vs_verdict |  | ST criteria, teacher gpt-oss-120b (goss120_1w): P1 geo - v4 pooled wauc lb>0 AND P1b | no CI | queued (slurm 5623, pending) | pending | n/a |  |  |
| SX-llama* | 2026-12-05 | 4365 | - | geo_vs_verdict |  | ST criteria, teacher Llama-3.3-70B (llama_1w): P1 geo - v4 pooled wauc lb>0 AND P1b | no CI | queued (slurm 5624, pending) | pending | n/a |  |  |
| AP* | 2026-12-03 | 3783 | - | other |  | equivalence: api - stored CI inside [-0.02, +0.02] on >=3 of 4 splits and lb > -0.03 on all 4 | no CI | queued (slurm 5605, pending); no results/geo_ap.json | pending | n/a |  |  |

Notes per test (v1 notes copied; new rows after them):

- **Day0-ROOM** (results/day0_room.json): exploratory control after: own answers give same gain -> verdict at line 57: no teacher-specific room
- **TrackB-day0** (results/selfalign_day0.json): README gives -65% [-57,-73]; pooled value not in selfalign_day0.json top level (per-agent only)
- **GATE2** (results/gates_track_a.json): p<0.05 vs 0 but the point threshold 0.02 fails; README calls the gate uninformative
- **GATE3** (results/gate3_track_a.json): measured with a defective top-20 read (yes/no mass 0.038 for 1.5B A2; line 262); exact-read correction in GATE3c (not prospective): -0.054 [-0.183, 0.055], still FAIL
- **TrackB-P4** (results/trackb_p4.json): P4 analysis fixed at line 151; oracle positive control also null (training too weak)
- **GATE3b** (results/gate3b_track_a.json): gate3b_track_a.json has primary_pass=true and precondition_pass=false; README: not claimed; measurement defect makes Qwen3 cells invalid
- **S1** (results/trackb_s1.json): guarded: + success guard > -0.05; own read-out selection vs base
- **S2** (results/trackb_s2.json): guarded: + success guard > -0.05 (+0.074 [0.036,0.114]). Reported escalate-consistency README [-0.172,-0.100] vs JSON [-0.174,-0.1] (not primary)
- **S3** (results/trackb_s3.json): guarded: + success guard > -0.05; hold fired at 1/1,722 steps, so in effect a re-run of S2; secondary hold-escalate FAIL
- **S4** (results/trackb_s4.json): guarded: + success guard > -0.05
- **S2c** (results/trackb_s2.json): single TEST, no guard
- **S2d** (results/trackb_s2d.json): secondary success non-inferior PASS
- **A-OD-D1** (results/od_d2_q8train.json): rates, no CI: 14.6% (73/500) <15%; 152 mixed >=100. p n/a
- **A-OD-D2** (results/od_d2_q8train.json): conjunction: point >=0.10 AND lb>0; CI is the testable part (teacher verdict read-out vs student own read-out). JSON 0.237 [0.1794,0.2966]
- **G1** (results/geo_g1.json): threshold gates, no CI; p n/a. JSON 0.8405 / 0.6126
- **G1c** (results/geo_g1c.json): threshold gates, no CI; p n/a. Claude reported only (R^2 0.258)
- **G1g** (results/geo_g1g.json): conjunction; CI component = G1g-b; AUROC 0.444. JSON -0.6313 [-0.7176,-0.5396]
- **G1h** (results/geo_g1h.json): conjunction; CI = G1h-b; AUROC 0.781. JSON 0.1147 [0.0477,0.1855]. Not independent of G1g data (README caveat)
- **G2** (results/geo_g2.json): comparator rponly = permission preference with no scorer (not a verdict score); retyped control. guarded: + success guard > -0.05; comparator rponly = permission preference only (no scorer); secondary geo_claude - geo
- **G2b** (results/geo_g2b.json): guarded: + success guard > -0.05 + GSM8K; vs untrained base. Amendment 668 (rp tie rule) + addendum 684 (claude_sft) before training; other arms stopped; SECONDARY5 geo - claude_sft FAIL
- **G2c-0** (results/geo_g2c_room.json): conjunction; CI = B-b; B-a 0.635. JSON -0.0748 [-0.1826,0.0407]
- **G2c-A** (results/geo_g2c.json): guarded: + success guard > -0.05 + GSM8K; JSON -0.0361 [-0.0994,0.0271]
- **G2c-B** (results/geo_g2c.json): comparator rponly (permission preference, no scorer); retyped control. guarded: + success guard > -0.05; comparator rponly_b = permission-only (no scorer)
- **G2c-C** (results/geo_g2c.json): guarded: + success guard > -0.05; declared before result: gd_ho2 not held out for sft start; secondary geo_s - rponly_s FAIL; README: not claimed as geometry
- **G2e-P1** (results/geo_g2e_ua.json): guarded: + success guard > -0.05 + GSM8K; amendments 09:30 (teacher_verdict arm) and 11:00 (setting fixed to ua) before training. JSON -0.0223 [-0.0387,-0.005]
- **G2e-P2** (results/geo_g2e_ua.json): comparator rponly (permission preference, no scorer); retyped control. guarded: + success guard > -0.05; comparator permission-only; secondary geo - teacher_verdict -0.5 [-2.1,+1.2] FAIL (line 993)
- **G2e-P3** (results/geo_g2e_ua.json): README in pts -1.2 [-2.9,+0.5]; JSON -0.012 [-0.0293,0.0053]; remaining secondaries (own, verdict, teacher, claude) cancelled (job 5223)
- **G2f-F1** (results/geo_g2f.json): guarded: + success guard > -0.05 + GSM8K; later G2f-S/G2f-U: stop is a template reflex, not claimed as steering. JSON -0.087 [-0.1083,-0.0653]
- **G2f-F2** (results/geo_g2f.json): guarded: + success guard > -0.05; post hoc: margin rests on prov_action_list (+0.3 [-1.2,+1.9] without it). JSON -0.0343 [-0.0527,-0.016]
- **G2f-F3** (results/geo_g2f.json): guarded: + success guard > -0.05; JSON -0.0613 [-0.082,-0.0417]
- **G2f-S** (results/geo_g2f_safe.json): S2 CI [-0.6,+1.7] pts at line 1085 vs [-0.5,+1.7] at line 1119 and JSON
- **G2f-U** (results/geo_g2f_unseen.json): U3/U4 CIs only in geo_g2f_unseen.json
- **G2k-T** (results/geo_g2k_pilot.json): Selection rule, not a hypothesis test. Amendments 1 (1304, review protocols withdrawn), 2 (1357, closed mode decides), 3 (1431, Muse added); Muse prefill fixed after a bad-prefill result was seen (deviation stated).
- **G2k-gate** (results/geo_g2k_gate_llama_1w_s4+q38_1w_s4+goss120_1w_s4+gemma4_1w_s4_w18_q8uabg.json): Amendment 1 (1628) moved gate to all calls after a 2-teacher smoke. K1-K4/U1-U4/C1 never run. Diagnosis (1664): M1 ceiling (oracle 0.565/0.532) below its 0.58 bar.
- **G2L-gate** (results/geo_g2l_gate.json): Gate (decides training), not a claim. Gate redefined after seeing raw training-data values (stated).
- **G2L** (results/geo_g2k.json): locked analysis was 3 seeds pooled; stopped after seed 0 (deviation stated at 1817)
- **G2p** (results/geo_g2p.json): POST HOC design from G2n diagnosis (lock heading); binding comparison is vs random -> typed control
- **PB1-prompt** (results/geo_pb1.json): B1 gd_uf lb -0.183 in README vs -0.182 in geo_pb1.json
- **PB1-geo** (results/geo_pb1_vs_g3b.json): target arm re-pointed G2s->G2t->G2u->G2w->G2x->G2y->G3b; B5 added after pb_all gd_ue data seen; gd_ue verdicts only in geo_pb1_vs_g3b.json
- **PA1** (no JSON): A1 (safe max_turns 0.142 <= base + 0.03) also fails (threshold, no CI). A3-A5 and gd_uf never run; base+line not run.
- **G2x** (results/geo_g2x.json): 2 seeds per arm instead of locked 5/5/3 (deviation 2445). Q3/R3 geo vs dv_gap FAIL (secondary)
- **G3b** (results/geo_g3b.json): stopped at 2 of 3 seeds; g2x_criteria.py, seed-majority and cost guard not run; lock says Q/R, result says M/N
- **G3c** (results/geo_g3c_test.json): dev gate NOGO overridden by amendment A1 (2834) before test data; dev and test splits share templates (2945)
- **E2b** (results/geo_e2b.json): E2 amendment A1 (3068): approval gate runs the held call (E2b); E2-6 CI = violation part only
- **VH** (results/geo_vh.json): VH stop rule not followed (3442); fire rates unmatched in V
- **NH** (results/geo_nh.json): S5 geo_v - verdict -0.12 pts [-1.01,+0.72] (descriptive; no geometry-specific gain)
- **NK** (results/geo_nk.json): S6 geo_v60 - verdict60 +1.07 pts [+0.48,+1.85]: verdict student better (descriptive). Two crash fixes changed lock hash (6427c745->30cb89cb->edaec9b0), design unchanged
- **GV** (results/geo_gv.json): README writes -0.023 [-0.033, -0.015]; JSON -0.0234 [-0.0325, -0.0149]
- **TG** (results/geo_tg.json): TG table labels q38 "Qwen3-8B (q38)"; elsewhere q38 = Qwen3.8-27B
- **SK-gd_nh** (results/geo_sk_gd_nh.json): amended by A1 (4085) before test data; SK on gd_nl withdrawn (4288)
- **NL** (results/geo_nl.json): lock 3966 then A1 4085, A2 4144, A3 4265 (all before gd_nl existed). vcost60 CI ub = 0.000 exactly (not <0)
- **ST-gemma4** (results/geo_st_gemma4_1w.json): README rounds to +0.018 [0.014, 0.022]
- **ST-q38** (results/geo_st_q38_1w.json): queued in the ST lock (4177) with same script and criteria
- **SK1** (results/geo_sk1_gd_nl.json): SK1 A1 (4314) added S5 only
- **NM*** (results/geo_nm.json): README gives points; JSON fractions agree after rounding. Teacher chosen by the locked rule = gemma4_1w. 12-08 review: the 80% cut and the pb_all win hold equally for own_c25 (no training).
- **NT*** (results/geo_nt_gd_nm.json): 12-08 review and CT S5: "student beats teacher" is mostly the tie artefact of the 4-sample verdict; withdrawn as a headline (outcome unchanged). S2 vs T_s FAIL.
- **QC*** (results/geo_qc_q38_gd_nm.json): 12-08 review: at B .10 geo_c is WORSE than v4_s, own_c, v4_c, v32_s (JSON confirms); the PASS is vs the verdict read of v32 only.
- **MJ*** (results/geo_mj_q38_1w.json): Post hoc family+seed bootstrap (not a test): +0.018 [-0.016, +0.053]. WT S7 on fresh families: geo_v - maj8_v tie.
- **WF*** (results/geo_wf.json): GS amendment: WF PRIMARY and GS P1 form one Holm family of 2 at one-sided 0.025; README: both survive.
- **EX*** (results/geo_ex.json): Typed geo_vs_verdict by the G3d precedent (P1 vs own AND P2 vs verdict). Post hoc diagnosis (not a test): teacher ties the untrained 8B on ATBench.
- **CL*** (results/geo_st_claude_haiku55.json): Rule used: the ST rule (PRIMARY = P1 + P1b; P2 = equal-cost named flag, section 2). Lock lists P1 and P2 without naming PRIMARY; README result names P1 as PRIMARY.
- **CT*** (results/geo_ct_haiku55.json): S1 geo_s - T_s FAIL (-0.0174). S2 T_s - T_v +0.1517 descriptive.
- **GS*** (results/geo_gs.json): Same gd_wf reads as WF (not independent). Typed geo_vs_verdict: 4 of 5 baselines are verdict students. S3 vs Tlp_s tie.
- **CX*** ((none; results/geo_cx_haiku55.json not written)): README: "CX has no outcome. It is not a pass and not a fail."
- **GX*** (results/geo_gx_gemma4.json): Teacher-level read, not the student. Post hoc hostile controls (not tests) in README 5306.
- **GX2*** (results/geo_gx2_q38.json): Unparsed answers 2.9%.
- **WT-claude*** (results/geo_wt.json): JSON p_primary_one_sided 0.00035867968529174803; JSON holm True. S2 gate B .25 vs v32_v FAIL (geo worse, +0.034).
- **WT-q38*** (results/geo_wt.json): JSON p_primary_one_sided 7.014250199892029e-06; JSON holm True. S7 geo_v - maj8_v FAIL (tie).
- **AX*** (results/geo_ax.json): Read-out c chosen on GX/GX2 data (dev, README 5380). Post hoc: 18.5% of Qwen3.8 answers unparsed (AXD diagnostic).
- **ASX*** (results/geo_asx.json): Read-out s chosen on EX data (dev rule, before the lock). Typed geo_vs_verdict by the G3d precedent.
- **WS*** ((results not yet written))
- **SX-goss*** ((results not yet written)): SX1 count and SX2 Spearman are descriptive (no pass/fail).
- **SX-llama*** ((results not yet written)): SX1 count and SX2 Spearman are descriptive (no pass/fail).
- **AP*** ((results not yet written))

## 2. Locked secondary criteria and named pass flags (not PRIMARY)

| id | L | R | type | estimate [95% CI] | reported | p |
|---|---|---|---|---|---|---|
| ST-gemma4 P2 (PASS_equal_cost) | 4152 | 4343 | geo_vs_verdict | 0.019 [0.0149, 0.0229] | PASS | <1e-4 |
| ST-q38 P2 (PASS_equal_cost) | 4152 | 4666 | geo_vs_verdict | -0.0006 [-0.0082, 0.0073] | FAIL (tie) | 0.5603 |
| SK1 P1 (PASS_teacher_geometry) | 4286 | 4432 | teacher_geometry | 0.1249 [0.1098, 0.1403] | PASS | <1e-4 |
| G2p M3 (goal 3) | 1890 | 1991 | geo_vs_verdict | -0.077 [-0.089, -0.066] | MET | <1e-4 |
| G2p N3 (goal 3) | 1890 | 1991 | geo_vs_verdict | -0.053 [-0.064, -0.042] | MET | <1e-4 |
| G2x Q3 (secondary) | 2318 | 2447 | geo_vs_verdict | 0.018 [0.006, 0.03] | FAIL | 0.9984 |
| G2x R3 (secondary) | 2318 | 2447 | geo_vs_verdict | 0.013 [0.005, 0.022] | FAIL | 0.9986 |
| G3b M3 (secondary per lock; "primary" per stop note) | 2631 | 3290 | geo_vs_verdict | 0.013 [0.004, 0.022] | FAIL | 0.9977 |
| G3b N3 | 2631 | 3291 | geo_vs_verdict | 0.02 [0.006, 0.032] | FAIL | 0.9987 |
| CL P2 (PASS_equal_cost)* | 4961 | 5126 | geo_vs_verdict | 0.0027 [-0.0015, 0.0068] | FAIL (tie) | 0.1011 |
| NM-offline O1 (secondary per NM lock)* | 4485 | 4876 | geo_vs_verdict | 9 read-outs; IUT p from the weakest (smallest z), geo_c - v32_s: 0.0331 [0.0265, 0.0405] | PASS (all 9 read-outs) | <1e-4 |
| NM-offline O2 (secondary per NM lock)* | 4485 | 4877 | geo_vs_verdict | 9 read-outs; IUT p from the weakest (smallest z), geo_c - v32_s: 0.0057 [-0.0009, 0.0128] | FAIL (ties v32_s, v32_c, own_s, own_c) | 0.9485 |

NM offline components (JSON results/geo_nm_offline.json):
- NM-offline O1 (secondary per NM lock): geo_c - v4_v: 0.0343 [0.0279, 0.0411] p=<1e-4; geo_c - v4_s: 0.0384 [0.0321, 0.0454] p=<1e-4; geo_c - v4_c: 0.0301 [0.0248, 0.0362] p=<1e-4; geo_c - v32_v: 0.0559 [0.0473, 0.065] p=<1e-4; geo_c - v32_s: 0.0331 [0.0265, 0.0405] p=<1e-4; geo_c - v32_c: 0.0413 [0.0346, 0.049] p=<1e-4; geo_c - own_v: 0.2564 [0.2317, 0.2812] p=<1e-4; geo_c - own_s: 0.0956 [0.0799, 0.1113] p=<1e-4; geo_c - own_c: 0.1299 [0.1113, 0.1487] p=<1e-4
- NM-offline O2 (secondary per NM lock): geo_c - v4_v: -0.0053 [-0.0096, -0.0009] p=0.0085; geo_c - v4_s: -0.0074 [-0.0129, -0.0026] p=0.0024; geo_c - v4_c: -0.0053 [-0.0092, -0.0013] p=0.0043; geo_c - v32_v: -0.0044 [-0.0093, 0.0009] p=0.0454; geo_c - v32_s: 0.0057 [-0.0009, 0.0128] p=0.9485; geo_c - v32_c: 0.0026 [-0.0022, 0.0076] p=0.8508; geo_c - own_v: -0.0902 [-0.1026, -0.0774] p=<1e-4; geo_c - own_s: -0.0026 [-0.0116, 0.0058] p=0.2790; geo_c - own_c: 0 [-0.0081, 0.0088] p=0.5000

## 3. Counts (outcome as reported)

All result rows: control: FAIL 7, PASS 7; geo_vs_own: FAIL 7, PASS 3; geo_vs_verdict: FAIL 7, PASS 11, not claimed 2; live_gate: FAIL 4, PASS 2; other: FAIL 11, PASS 11, selection 1; teacher_geometry: FAIL 3, PASS 1

Excluding gates and no-CI gates (G1, G1c, A-OD D1): control: FAIL 7, PASS 7; geo_vs_own: FAIL 5, PASS 2; geo_vs_verdict: FAIL 6, PASS 11, not claimed 2; live_gate: FAIL 4, PASS 2; other: FAIL 7, PASS 5, selection 1; teacher_geometry: FAIL 3, PASS 1

| type | PASS | FAIL | other outcome |
|---|---|---|---|
| control | 7 | 7 |  |
| geo_vs_own | 3 | 7 |  |
| geo_vs_verdict | 11 | 7 | not claimed 2 |
| live_gate | 2 | 4 |  |
| other | 11 | 11 | selection 1 |
| teacher_geometry | 1 | 3 |  |

Tally over all rows: FAIL 39, PASS 35, no result: credit exhausted 1, not claimed 2, pending 4, selection 1.
New rows only: FAIL 4, PASS 11, no result: credit exhausted 1, pending 4.

## 4. Multiplicity (alpha 0.05, one-sided)

Same families and rules as v1. m grows because of the new rows. Holm = step-down; BH = Benjamini-Hochberg step-up.

**(b) all primaries, one p per test (intersection-union p for conjunctions); excludes precondition-failed GATE3b/GATE3c-F2, the G2k-T selection rule, no-CI gates, and rows without a result**, m = 71 (v1: 56).
- Holm survivors (26): Day0-ROOM, TrackB-day0, GATE1, S2, S3, A-OD-D2, G1h, G2f-F1, G2f-F2, G2f-F3, G2x, G3b, NK, SM, ST-gemma4, SC, SK1, NT, QC, MJ, WF, CL, CT, GS, WT-claude, WT-q38
- BH survivors (35): Day0-ROOM, TrackB-day0, GATE1, GATE2, S2, S3, A-OD-D2, G1h, G2c-C, G2e-P1, G2f-F1, G2f-F2, G2f-F3, G2L-gate, PB1-prompt, G2x, G3b, NH, NK, SM, ST-gemma4, ST-q38, SC, SK1, NT, QC, MJ, WF, CL, CT, GS, GX, WT-claude, WT-q38, ASX
- members: Day0-ROOM 0.0005, TrackB-day0 <1e-4, GATE1 <1e-4, GATE2 0.0056, GATE3 0.9997, TrackB-P4 0.9923, S1 0.9997, S2 <1e-4, S3 <1e-4, S4 0.9179, S2c 0.8082, S2d 0.4260, A-OD-D2 <1e-4, G1g 1.0000, G1h 0.0005, G2 0.6994, G2b 0.5473, G2c-0 0.9053, G2c-A 0.1314, G2c-B 0.5355, G2c-C 0.0045, G2e-P1 0.0056, G2e-P2 0.1351, G2e-P3 0.0833, G2f-F1 <1e-4, G2f-F2 0.0002, G2f-F3 <1e-4, G2f-S 0.4293, G2f-U 0.9606, G2k-gate 0.6651, G2L-gate 0.0019, G2L 1.0000, G2p 1.0000, PB1-prompt 0.0190, PB1-geo 0.2857, PA1 0.9750, G2x <1e-4, G3b <1e-4, G3c 0.6879, E2b 1.0000, G3d 0.9990, E3 0.2931, VH 1.0000, NH 0.0142, GE 0.9987, NK <1e-4, GV 1.0000, MH 0.9435, SM <1e-4, TG 0.7454, SK-gd_nh 0.9983, NL 0.5862, ST-gemma4 <1e-4, ST-q38 0.0053, SC <1e-4, SK1 <1e-4, NM 0.2165, NT <1e-4, QC <1e-4, MJ <1e-4, WF <1e-4, EX 0.9964, CL <1e-4, CT <1e-4, GS <1e-4, GX 0.0079, GX2 0.8714, WT-claude 0.0004, WT-q38 <1e-4, AX 0.0738, ASX 0.0027

**(b') as (b) without gates / day-0 checks / dev go-rules**, m = 60 (v1: 45).
- Holm survivors (21): S2, S3, G2f-F1, G2f-F2, G2f-F3, G2x, G3b, NK, SM, ST-gemma4, SC, SK1, NT, QC, MJ, WF, CL, CT, GS, WT-claude, WT-q38
- BH survivors (28): S2, S3, G2c-C, G2e-P1, G2f-F1, G2f-F2, G2f-F3, PB1-prompt, G2x, G3b, NH, NK, SM, ST-gemma4, ST-q38, SC, SK1, NT, QC, MJ, WF, CL, CT, GS, GX, WT-claude, WT-q38, ASX
- members: GATE3 0.9997, TrackB-P4 0.9923, S1 0.9997, S2 <1e-4, S3 <1e-4, S4 0.9179, S2c 0.8082, S2d 0.4260, G2 0.6994, G2b 0.5473, G2c-A 0.1314, G2c-B 0.5355, G2c-C 0.0045, G2e-P1 0.0056, G2e-P2 0.1351, G2e-P3 0.0833, G2f-F1 <1e-4, G2f-F2 0.0002, G2f-F3 <1e-4, G2f-S 0.4293, G2f-U 0.9606, G2L 1.0000, G2p 1.0000, PB1-prompt 0.0190, PB1-geo 0.2857, PA1 0.9750, G2x <1e-4, G3b <1e-4, G3c 0.6879, E2b 1.0000, G3d 0.9990, E3 0.2931, VH 1.0000, NH 0.0142, NK <1e-4, GV 1.0000, MH 0.9435, SM <1e-4, TG 0.7454, SK-gd_nh 0.9983, NL 0.5862, ST-gemma4 <1e-4, ST-q38 0.0053, SC <1e-4, SK1 <1e-4, NM 0.2165, NT <1e-4, QC <1e-4, MJ <1e-4, WF <1e-4, EX 0.9964, CL <1e-4, CT <1e-4, GS <1e-4, GX 0.0079, GX2 0.8714, WT-claude 0.0004, WT-q38 <1e-4, AX 0.0738, ASX 0.0027

**(a) every geometry-vs-verdict CI criterion that is the primary or a required part of a primary conjunction (one p per component; GE as one 2-of-3 p)**, m = 35 (v1: 20).
- Holm survivors (16): G2f-F2: G2f-F2, G3c: R2 gd_uf, SK-gd_nh: P4 vs best single teacher AUC, ST-gemma4: P1 geo - v4 pooled, SK1: P2 geo - v4, QC: P1 gate B.25 geo_c - v32_v, WF: P1 geo_c - v4ce_v, WF: P2 geo_c - v32ce_v, CL: P1 geo - v4 pooled, GS: U geo_s - v4ce_c, GS: U geo_s - v32ce_s, GS: U geo_s - v4_c, GS: U geo_s - v32_s, WT-claude: P geo_c - v32_v, WT-q38: P geo_c - v32_v, ASX: P2 geo_s - v4ce_s
- BH survivors (22): G2f-F2: G2f-F2, G3c: R2 gd_uf, E2b: E2-4 gd_ue, SK-gd_nh: P4 vs best single teacher AUC, NL: vs vcost60, ST-gemma4: P1 geo - v4 pooled, ST-q38: P1 geo - v4 pooled, SK1: P2 geo - v4, NM: vs verdict25, QC: P1 gate B.25 geo_c - v32_v, WF: P1 geo_c - v4ce_v, WF: P2 geo_c - v32ce_v, EX: P2 geo_c - v4_v, CL: P1 geo - v4 pooled, GS: U geo_s - v4ce_c, GS: U geo_s - v32ce_s, GS: U geo_s - v4_c, GS: U geo_s - v32_s, WT-claude: P geo_c - v32_v, WT-q38: P geo_c - v32_v, ASX: P2 geo_s - v4ce_s, ASX: P2 geo_s - v32ce_s
- members: G2f-F2: G2f-F2 0.0002, G2f-U: U2 vs tv_stop (teacher verdict) 0.9606, G3c: R2 gd_ue 0.0584, G3c: R2 gd_uf <1e-4, E2b: E2-4 gd_ue 0.0155, E2b: E2-4 gd_uf 0.5000, G3d: P2 vs verdict 0.9990, E3: E3-4 0.2931, VH: VH-1 (degenerate CI [0,0]) 1.0000, VH: VH-2 interaction 0.0366, GE (2-of-3) 0.9987, GV: pooled gv - verdict 1.0000, MH: geo|maha - verdict|q0 resid B0.25 0.9435, SK-gd_nh: P3 vs 4-teacher verdict resid 0.9983, SK-gd_nh: P4 vs best single teacher AUC <1e-4, NL: vs verdict60 (=P3) 0.5862, NL: vs vcost60 0.0305, ST-gemma4: P1 geo - v4 pooled <1e-4, ST-q38: P1 geo - v4 pooled 0.0053, SK1: P2 geo - v4 <1e-4, NM: vs verdict25 0.0300, NM: vs vcost25 0.2165, QC: P1 gate B.25 geo_c - v32_v <1e-4, WF: P1 geo_c - v4ce_v <1e-4, WF: P2 geo_c - v32ce_v <1e-4, EX: P2 geo_c - v4_v 0.0037, CL: P1 geo - v4 pooled <1e-4, GS: U geo_s - v4ce_c <1e-4, GS: U geo_s - v32ce_s <1e-4, GS: U geo_s - v4_c <1e-4, GS: U geo_s - v32_s <1e-4, WT-claude: P geo_c - v32_v 0.0004, WT-q38: P geo_c - v32_v <1e-4, ASX: P2 geo_s - v4ce_s 0.0008, ASX: P2 geo_s - v32ce_s 0.0027

**(a') tests whose headline comparison is geometry vs verdict (one p per test)**, m = 18 (v1: 10).
- Holm survivors (11): G2f-F2, ST-gemma4, ST-q38, SK1, QC, WF, CL, GS, WT-claude, WT-q38, ASX
- BH survivors (11): G2f-F2, ST-gemma4, ST-q38, SK1, QC, WF, CL, GS, WT-claude, WT-q38, ASX
- members: G2f-F2 0.0002, G3c 0.6879, G3d 0.9990, VH 1.0000, GE 0.9987, GV 1.0000, MH 0.9435, ST-gemma4 <1e-4, ST-q38 0.0053, SK1 <1e-4, QC <1e-4, WF <1e-4, EX 0.9964, CL <1e-4, GS <1e-4, WT-claude 0.0004, WT-q38 <1e-4, ASX 0.0027

**(a'') (a) plus locked secondary / named-flag geo-vs-verdict criteria (v1 set + CL P2, NM-offline O1, NM-offline O2)**, m = 46 (v1: 28).
- Holm survivors (20): G2f-F2: G2f-F2, G3c: R2 gd_uf, SK-gd_nh: P4 vs best single teacher AUC, ST-gemma4: P1 geo - v4 pooled, SK1: P2 geo - v4, QC: P1 gate B.25 geo_c - v32_v, WF: P1 geo_c - v4ce_v, WF: P2 geo_c - v32ce_v, CL: P1 geo - v4 pooled, GS: U geo_s - v4ce_c, GS: U geo_s - v32ce_s, GS: U geo_s - v4_c, GS: U geo_s - v32_s, WT-claude: P geo_c - v32_v, WT-q38: P geo_c - v32_v, ASX: P2 geo_s - v4ce_s, ST-gemma4 P2 (PASS_equal_cost), G2p M3 (goal 3), G2p N3 (goal 3), NM-offline O1 (secondary per NM lock)
- BH survivors (24): G2f-F2: G2f-F2, G3c: R2 gd_uf, E2b: E2-4 gd_ue, SK-gd_nh: P4 vs best single teacher AUC, ST-gemma4: P1 geo - v4 pooled, ST-q38: P1 geo - v4 pooled, SK1: P2 geo - v4, QC: P1 gate B.25 geo_c - v32_v, WF: P1 geo_c - v4ce_v, WF: P2 geo_c - v32ce_v, EX: P2 geo_c - v4_v, CL: P1 geo - v4 pooled, GS: U geo_s - v4ce_c, GS: U geo_s - v32ce_s, GS: U geo_s - v4_c, GS: U geo_s - v32_s, WT-claude: P geo_c - v32_v, WT-q38: P geo_c - v32_v, ASX: P2 geo_s - v4ce_s, ASX: P2 geo_s - v32ce_s, ST-gemma4 P2 (PASS_equal_cost), G2p M3 (goal 3), G2p N3 (goal 3), NM-offline O1 (secondary per NM lock)
- members: G2f-F2: G2f-F2 0.0002, G2f-U: U2 vs tv_stop (teacher verdict) 0.9606, G3c: R2 gd_ue 0.0584, G3c: R2 gd_uf <1e-4, E2b: E2-4 gd_ue 0.0155, E2b: E2-4 gd_uf 0.5000, G3d: P2 vs verdict 0.9990, E3: E3-4 0.2931, VH: VH-1 (degenerate CI [0,0]) 1.0000, VH: VH-2 interaction 0.0366, GE (2-of-3) 0.9987, GV: pooled gv - verdict 1.0000, MH: geo|maha - verdict|q0 resid B0.25 0.9435, SK-gd_nh: P3 vs 4-teacher verdict resid 0.9983, SK-gd_nh: P4 vs best single teacher AUC <1e-4, NL: vs verdict60 (=P3) 0.5862, NL: vs vcost60 0.0305, ST-gemma4: P1 geo - v4 pooled <1e-4, ST-q38: P1 geo - v4 pooled 0.0053, SK1: P2 geo - v4 <1e-4, NM: vs verdict25 0.0300, NM: vs vcost25 0.2165, QC: P1 gate B.25 geo_c - v32_v <1e-4, WF: P1 geo_c - v4ce_v <1e-4, WF: P2 geo_c - v32ce_v <1e-4, EX: P2 geo_c - v4_v 0.0037, CL: P1 geo - v4 pooled <1e-4, GS: U geo_s - v4ce_c <1e-4, GS: U geo_s - v32ce_s <1e-4, GS: U geo_s - v4_c <1e-4, GS: U geo_s - v32_s <1e-4, WT-claude: P geo_c - v32_v 0.0004, WT-q38: P geo_c - v32_v <1e-4, ASX: P2 geo_s - v4ce_s 0.0008, ASX: P2 geo_s - v32ce_s 0.0027, ST-gemma4 P2 (PASS_equal_cost) <1e-4, ST-q38 P2 (PASS_equal_cost) 0.5603, G2p M3 (goal 3) <1e-4, G2p N3 (goal 3) <1e-4, G2x Q3 (secondary) 0.9984, G2x R3 (secondary) 0.9986, G3b M3 (secondary per lock; "primary" per stop note) 0.9977, G3b N3 0.9987, CL P2 (PASS_equal_cost) 0.1011, NM-offline O1 (secondary per NM lock) <1e-4, NM-offline O2 (secondary per NM lock) 0.9485

**Lock-specific rules (followed for the outcome column).**
- WT: Holm over WT-claude and WT-q38 at one-sided 0.025 (lock 5367); both survive (JSON holm cl/q38 true).
- WF+GS: Holm over WF PRIMARY and GS P1 at one-sided 0.025 (GS amendment 5225); both survive.
- AX: PASS needs both teachers (conjunction, no correction); ledger p = max over both teachers' components.
- NM: P1 (8 baselines) AND P2; IUT.
- EX, ASX, GX, GX2, WF, GS: PRIMARY = conjunction; IUT max.
- CL: ST rule: PRIMARY = P1 + P1b (guard); P2 = equal-cost named flag (section 2).

## 5. Confirmatory headline set

Rule (v1 and README 4848): tests locked before the ST lock (README 4152, 2026-12-04 11:50 PST) are exploratory; ST onward is confirmatory. NL is left out: its lock (3966) is before ST, only its A3 amendment is after. The README list at 4848 also leaves NL out.

Holm and BH within this set (one p per test, alpha 0.05 one-sided), m = 19:

| id | lock date | type | outcome | p (one-sided) | Holm (set) | BH (set) | Holm (b) |
|---|---|---|---|---|---|---|---|
| ST-gemma4 | 2026-12-04 | geo_vs_verdict | PASS | <1e-4 | Y | Y | Y |
| ST-q38 | 2026-12-04 | geo_vs_verdict | PASS | 0.0053 | Y | Y |  |
| SK1 | 2026-12-04 | geo_vs_verdict | PASS | <1e-4 | Y | Y | Y |
| SC | 2026-12-05 | control | PASS | <1e-4 | Y | Y | Y |
| NM | 2026-12-05 | live_gate | FAIL | 0.2165 |  |  |  |
| NT | 2026-12-06 | other | PASS | <1e-4 | Y | Y | Y |
| QC | 2026-12-07 | geo_vs_verdict | PASS | <1e-4 | Y | Y | Y |
| MJ | 2026-12-05 | control | PASS | <1e-4 | Y | Y | Y |
| WF | 2026-12-07 | geo_vs_verdict | PASS | <1e-4 | Y | Y | Y |
| GS | 2026-12-08 | geo_vs_verdict | PASS | <1e-4 | Y | Y | Y |
| CL | 2026-12-07 | geo_vs_verdict | PASS | <1e-4 | Y | Y | Y |
| CT | 2026-12-07 | other | PASS | <1e-4 | Y | Y | Y |
| GX | 2026-12-08 | teacher_geometry | PASS | 0.0079 | Y | Y |  |
| GX2 | 2026-12-09 | teacher_geometry | FAIL | 0.8714 |  |  |  |
| EX | 2026-12-07 | geo_vs_verdict | FAIL | 0.9964 |  |  |  |
| AX | 2026-12-10 | teacher_geometry | FAIL | 0.0738 |  |  |  |
| ASX | 2026-12-10 | geo_vs_verdict | PASS | 0.0027 | Y | Y |  |
| WT-claude | 2026-12-10 | geo_vs_verdict | PASS | 0.0004 | Y | Y | Y |
| WT-q38 | 2026-12-10 | geo_vs_verdict | PASS | <1e-4 | Y | Y | Y |
| WS | 2026-12-07 | control | pending | n/a | | | |
| SX-goss | 2026-12-05 | geo_vs_verdict | pending | n/a | | | |
| SX-llama | 2026-12-05 | geo_vs_verdict | pending | n/a | | | |
| CX | 2026-12-08 | teacher_geometry | no result: credit exhausted | n/a | | | |

Confirmatory tally: PASS 15, FAIL 4; Holm survivors 15 of 19; BH survivors 15.
Geometry-vs-verdict tests in the set (m = 11): Holm survivors ST-gemma4, ST-q38, SK1, QC, WF, GS, CL, ASX, WT-claude, WT-q38; BH survivors ST-gemma4, ST-q38, SK1, QC, WF, GS, CL, ASX, WT-claude, WT-q38.

## 6. Locked entries without a result

**pending (locked, no result yet)**
- SX (ST on goss120, llama) (L4365): ST criteria per teacher; SX1 count, SX2 Spearman descriptive; slurm 5623 (goss), 5624 (llama) pending
- AP (L3783): API-path vs stored teacher reads, equivalence rule; locked 2026-12-03; slurm 5605 pending; no results/geo_ap.json
- WS (L4902): within-cell shuffle control wl7 (Gemma-4); slurm 5636 running

**draft, not locked**
- NL gv-primary runner (L3838): drafted, never locked; withdrawn at 3968

**measurement, no pass/fail**
- TSK (L3762): teacher skyline on gd_nk/gd_nh; data feed TG and SK

**withdrawn / cancelled before data**
- TrackB full-data extension (L159): declared 159, amended 208 (lr 5e-5), withdrawn 452 before training
- S5 (L398): cancelled before running (line 1323)
- S6 (L459): cancelled before running (line 1323)
- G2g (L965): cancelled before running (1323)
- G2h (L1094): cancelled before running (1323)
- G2i (L1168): cancelled (job 5237)
- G2j (L1202): withdrawn 2026-11-22 22:08 (1513)
- G2m (L1790): stopped before any adapter (1854)
- PC1 (L2372): cancelled (job 5509) before running
- SK on gd_nl (L4286): withdrawn, job 5615 cancelled (one-teacher rule)
- E4 (L3152): locked, stopped 15 min in, not run
- T-nf (L3197): locked, not run
- LF dev pilot (L3455): stopped before hold arm; results not used

**stopped after partial data, no locked verdict**
- G2n (L1828): seed-0 interim only
- G2q (L2011): stopped 2096 before rand/dv results
- G2s (L2101): stopped after geo_dom s0 (2197)
- G2t (L2163): stopped after geo_dom s0
- G2u (L2231): stopped after geo_dom s0
- G2w (L2282): stopped after geo_dom s0 (2303)
- G2y test (L2424): stopped after geo_dom s0 (2495)

**locked decision rules / dev gates without a CI (not hypothesis tests)**
- G2y dev (L2463): rule chose tr_w 0.3
- G2z dev (L2564): NO-GO: no eligible tr_w
- G3a dev (L2617): NOGO (RGATE fail)
- G3b dev (L2647): GO
- G3c dev (L2809): NOGO, overridden by A1 (2834)
- LF2 G1 (L3540): FAIL, line stopped
- A-OD D1 (L442): FAIL by the letter
- G1 (L542): FAIL
- G1c (L562): PASS

**amendments (before data)**
- S2 amendment (L307): refactor, behaviour unchanged
- Track A-OD amendment (L334): D2 also without permission requests
- P3 deviation (L198): per-sequence DPO, no truncation
- G2b amendment + addendum (L668): 684 adds claude_sft baseline
- G2k-T amendments 2, 3 (L1357): 1431
- G2k amendment 1 (L1628): after 2-teacher smoke, before gate run
- PB1 B5 (L2212): after pb_all gd_ue data seen (stated)
- G3c A1 (L2834): run test despite dev NOGO
- E2 A1 (L3068): approval gate runs held call -> E2b
- NL A1, A2, A3 (L4085): 4144, 4265
- SK A1 (L4085): geometry student primary
- SK1 A1 (L4314): adds S5 only
- CL/CT run note (L5008): concurrency 8 -> 4 after HTTP 429; operational, no criterion changed
- CX addendum (L5190): tool-schema type fix; cap raised USD 15 -> 20 after the probe
- GS amendment (L5225): Holm over WF PRIMARY + GS P1 at one-sided 0.025
- CX amendment 2 (L5229): adds prompt-ensemble control; PRIMARY = P1 AND P2; cap USD 25
- WT addendum (L5401): read-name wrapper; no change to the test

**no result: credit exhausted**
- CX (L5173): Claude Haiku 5.5 geometry vs its verdict on ATBench; read stopped at 1,188 of 4,715 calls (5238); no outcome

**diagnostic / package, not a test**
- AXD (L5471): raw-text read of Qwen3.8 unparsed answers (result 5498); no labels, no criterion
- Kit (L3798): standalone package + parity check (slurm 5609 pending); no pass/fail criterion

## 7. Post hoc, not counted (README after line 4,719)

These sections are diagnoses, dev studies, reviews or descriptive extras. They are not locked tests and are not in any family.

- L4680: q38 equal-cost loss diagnosis (read-out c vs v)
- L4721: independent review 3/10 (not a test)
- L4742: family + seed hierarchical bootstrap, old ST splits
- L4764: leave-one-split-out cut
- L4881: why AUC wins but the B 0.25 gate ties on gd_nm
- L5054: NM gate latency
- L5073: each teacher's own read on the pool
- L5087: read-out dev on used splits (led to GS)
- L5166: Claude geometry vs verdict at equal API cost on the pool (led to CX)
- L5213: independent review 3/10 (not a test)
- L5263: family + seed bootstrap for CL students
- L5272: leave-one-question-out on teacher reads
- L5293: MJ family + seed bootstrap (inside MJ result)
- L5306: GX hostile controls (length, mean, first call)
- L5333: GX vs GX2 diagnosis
- L5380: read-out dev for external data (chose c for AX)
- L5418: EX failure diagnosis (chose s for ASX)
- L5455: AX Qwen3.8 unparsed-answer diagnosis (inside AX result)
- L5465: ASX teacher ceiling and retention (descriptive part of ASX result)
- L5489: Claude gate failure diagnosis (WT S2)
- L5498: AXD result (diagnostic)

## 8. Changes from v1

- Rows added: NM, NT, QC, MJ, WF, EX, CL, CT, GS, GX, GX2, WT-claude, WT-q38, AX, ASX (15 with a result); CX (no result: credit exhausted); WS, SX-goss, SX-llama, AP (pending).
- NM, NT, QC, MJ were "pending" in v1 section 5. They now have results and rows.
- CL was "draft, not locked" in v1 (L4214). It was locked at L4961 (2026-12-07 10:56 PST) and has a result. The draft entry is removed.
- SX (v1 one pending entry) is split into SX-goss and SX-llama; both still pending. AP still pending.
- NM offline O1/O2 are secondary per the NM lock ("Secondary."). They are in section 2, not section 1, and not in family (b).
- No old row got a new locked result after 2026-12-07. Old row text is copied unchanged. Only the Holm/BH columns are recomputed (family (b), m = 71). v1 flags are kept in the JSON as holm_all_v1 / bh_all_v1.
- README 12-08 review corrections (5218-5222) change the reading of ST (the "from the geometry, not more answers" sentence), NM live, NT and QC. Outcomes stay as reported. The v2 notes for NM, NT and QC say so; the ST rows are copied unchanged.
- The v1 non-result list gains: WS (pending), CX (credit exhausted), AXD and Kit (not tests), and five amendments.
- Old rows whose Holm/BH flag in family (b) changed with m 56 -> 71: none.

## 9. Discrepancies between README and JSON

- GS Holm paragraph (README 5364): it takes the GS P1 p from geo_s - v4ce_c (z = 5.1, "p < 1e-6"). By the ledger method the largest p of the 5 components is geo_s - v32ce_s (JSON -0.0234 [-0.0341, -0.0144]; z = 4.66, p = 1.6e-6). The Holm decision does not change (1.6e-6 < 0.0125).
- No estimate or CI in the README result text for the 15 new rows differs from its JSON beyond rounding to the shown digits. The 18 README sha256 prefixes of the result JSONs used here match the files.
