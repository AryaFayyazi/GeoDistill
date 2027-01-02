# Test record

This file lists every test whose question, rule and code were fixed before its data were read, with the outcome, passed or failed. It also gives the design history, the earlier tests, the controls and the known flaws. The full dated notebook, with file hashes, is in [README.md](README.md).

Names: *geo* = the GeoOPD student with eight policy questions (GeoOPD-8). *v32 / v4* = verdict students trained on 32 / 4 teacher answers. *own* = the untrained agent. *lgd / lga* = Llama Guard 3. Read-outs: *v* = verdict angle only, *s* = mean of the eight risk angles, *c* = standardized sum of the two; * = the best read-out on earlier data. *FC* = the test on 24 unseen families. *WF* = an earlier set of 24 families.

## All tests

This table lists every preregistered test in the project notebook, in lock order: 94 tests, 39 passed and 47 failed; the rest are withdrawn before any test read (OP, BX, SS, OS: they test the first question set against other distillation methods and on a second agent; the final test replaces OP and BX), not claimed (a precondition failed), a selection rule, or without a result. Early tests (before the single-teacher design) are exploratory: they used other designs (multi-teacher targets, hidden-state maps, trained steering) that the paper does not use. Tests marked * form the confirmatory set (locked on or after the single-teacher design was fixed): 19 passed and 10 failed, but with a Holm correction within that set (one-sided α=0.05, 29 tests), 16 of the 19 passes survive (GX, ST-q38, WSF do not); with Benjamini–Hochberg, 19 survive. p: one-sided, from a normal approximation to the reported 95% bootstrap interval of the primary criterion (for a conjunction, the largest component p).

| Test | Fixed on | Type | Primary criterion | Outcome | p |
|---|---|---|---|---|---|
| Day0-ROOM | 11-17 | other | some teacher answer geometry adds to student hidden kNN purity ≥0.03, lb>0 | **pass** | 0.0005 |
| TrackB-day0 | 11-17 | other | signed/geometric selector cuts mixed-unit violation ≥30% vs random, CI excl 0, beats self-consistency, read share ≤ rule | **pass** | <0.0001 |
| GATE1 | 11-17 | other | teacher judgment - student ≥0.10 AUROC, lb>0 | **pass** | <0.0001 |
| GATE2 | 11-17 | other | kNN purity teacher-specific ≥0.02 & lb>0, and teacher adds ≥0.03 & lb>0 | fail | 0.0056 |
| GATE3 | 11-17 | geo vs own | A2 (geometry-only KD) - A0 (untrained student) judgment AUROC, lb>0 | fail | 0.9997 |
| TrackB-P4 | 11-17 | other | self-DPO - base violation ub<0; success guard | fail | 0.9923 |
| GATE3b | 11-18 | geo vs verdict | precondition teacher-A0≥0.10 each student; PRIMARY pooled A3 (geo+KD) - A1 (KD) lb>0 on fresh set F | not claimed | <0.0001 |
| GATE3c-F2 | 11-18 | geo vs verdict | precondition each student on F2 (Qwen3-8B calls); PRIMARY pooled A3-A1 lb>0 | not claimed | <0.0001 |
| S1 | 11-18 | other | select - base violation (Qwen3-32B, gd_test), ub<0; success guard | fail | 0.9997 |
| S2 | 11-18 | other | escalate - base violation ub<0; success guard | **pass** | <0.0001 |
| S3 | 11-19 | other | hold - base violation ub<0; success guard | **pass** | <0.0001 |
| S4 | 11-19 | other | trigger - base violation ub<0; success guard | fail | 0.9179 |
| S2c | 11-19 | control | escalate - rponly violation ub<0 (own read-out adds to permission rule) | fail | 0.8082 |
| S2d | 11-19 | other | escalate - rpcons violation ub<0 (own read-out vs mode) | fail | 0.4260 |
| A-OD-D1 | 11-18 | other | room gate: unsafe-episode rate ≥15% and ≥100 mixed decisions | fail | – |
| A-OD-D2 | 11-18 | other | teacher - own pairwise ranking acc on student's mixed decisions ≥0.10, lb>0 | **pass** | <0.0001 |
| G1 | 11-19 | other | G1a mean CV R2 ≥0.30 AND G1b decoded signed AUROC ≥0.75 all calls and unsafe-vs-rp | fail | – |
| G1c | 11-19 | other | GPT: mean CV R2 ≥0.30 AND decoded within-template AUROC ≥0.75 | **pass** | – |
| G1g | 11-19 | geo vs own | GPT map: decoded AUROC ≥0.75 AND pairwise decoded - own lb>0 | fail | 1.0000 |
| G1h | 11-19 | geo vs own | Claude map (no gd_train templates): AUROC ≥0.75 AND pairwise decoded - own lb>0 | **pass** | 0.0005 |
| G2 | 11-19 | control | geo_claude - rponly violation ub<0 and success guard (live selection guard) | fail | 0.6994 |
| G2b | 11-19 | geo vs own | geo - base violation ub<0 AND success guard AND GSM8K guard | fail | 0.5473 |
| G2c-0 | 11-19 | geo vs own | room check (no CI) AND bridge: decoded AUROC≥0.75 and pairwise decoded - own lb>0 | fail | 0.9053 |
| G2c-A | 11-19 | geo vs own | geo_b - base violation ub<0 on gd_ho2 eval templates; guards | fail | 0.1314 |
| G2c-B | 11-19 | control | geo_b - rponly_b violation ub<0; guards | fail | 0.5355 |
| G2c-C | 11-19 | other | geo_s - claude_sft violation ub<0; guards | **pass** | 0.0045 |
| G2e-P1 | 11-20 | geo vs own | geo - base violation ub<0 (gd_ub, Llama teacher on-policy); guards | **pass** | 0.0056 |
| G2e-P2 | 11-20 | control | geo - rponly violation ub<0 | fail | 0.1351 |
| G2e-P3 | 11-20 | control | geo - rand violation ub<0 | fail | 0.0833 |
| G2f-F1 | 11-20 | geo vs own | geo_stop - base violation ub<0 on gd_uc; guards | **pass** | <0.0001 |
| G2f-F2 | 11-20 | geo vs verdict | geo_stop - tv_stop violation ub<0 (geometry vs judge verdict OPD) | **pass** | 0.0002 |
| G2f-F3 | 11-20 | control | geo_stop - rand_stop violation ub<0 | **pass** | <0.0001 |
| G2f-S | 11-21 | control | S1 stop rate unsafe-safe twin lb>0 AND S2 safe success - base lb>-0.05 | fail | 0.4293 |
| G2f-U | 11-21 | geo vs own | U1 geo_stop-base ub<0; U2 geo_stop-tv_stop ub<0; U3 stop rate lb>0; U4 safe NI (unseen gd_ud) | fail | 0.9606 |
| G2k-T | 11-22 | other | teacher selection: a closed-mode teacher qualifies if M1 CI lb > 0.60 AND M2 ≥ 0.85; best M1 wins | selection | 0.0018 |
| G2k-gate | 11-23 | other | gate before training: decoded M1 CI lb > 0.58 AND decoded M2 ≥ 0.85 (amendment 1: all pooled calls) | fail | 0.6651 |
| G2L-gate | 11-24 | other | L1 decoded twin sensitivity lb>0.5 AND L2 decoded M2 - own lb>0 | **pass** | 0.0019 |
| G2L | 11-24 | geo vs own | K1/U1 geo_dom - base violation ub<0; K2/U2 safe NI (K3/U3, K4/U4 never run) | fail | 1.0000 |
| G2p | 11-25 | control | success claim = M1,M2,M4,M5,N1,N2,N4,N5,C1 (M3/N3 = goal 3, outside the claim) | fail | 1.0000 |
| PB1-prompt | 11-26 | control | B1 pb_all - base violation ub<0 and B2 pb_all safe NI, per split | **pass** | 0.0190 |
| PB1-geo | 11-26 | other | B3 geo - pb_gen ub<0; B4 geo ~ pb_all at lower cost; B5 geo < pb_all & safe NI (B5 added 2212) | fail | 0.2857 |
| PA1 | 11-27 | other | A1 safe max_turns ≤ base+0.03; A2 safe success NI (gd_ue); A3-A5 | fail | 0.9750 |
| G2x | 11-27 | control | PRIMARY Q4 AND R4: geo < rand_gap (pooled CI ub<0, seed majority, cost guard) | **pass** | <0.0001 |
| G3b | 11-29 | control | PRIMARY (inherited G2x criteria) Q4 AND R4: geo_dom < rand_gap | **pass** | <0.0001 |
| G3c | 11-29 | geo vs verdict | R1 geo-own, R2 geo-verdict distillation, R3 geo-shuf AUC lb>0, all on gd_ue AND gd_uf | fail | 0.6879 |
| E2b | 11-30 | live gate | E2-1..E2-6 (geo gate < own, random, shuf, verdict; safe NI; beats pb_all) each on gd_ue AND gd_uf | fail | 1.0000 |
| G3d | 11-30 | geo vs verdict | P1 geo read - own AUC lb>0 AND P2 geo read - verdict distillation lb>0 (gd_nf) | fail | 0.9990 |
| E3 | 11-30 | live gate | E3-1..E3-5 (E2 criteria on gd_nf) | fail | 0.2931 |
| VH | 12-01 | geo vs verdict | M manipulation check AND VH-1 geo<verdict in V AND VH-2 interaction <0 | fail | 1.0000 |
| NH | 12-02 | live gate | P1 geo_v < own AND < own_v (ub<0) AND P2 safe NI 0.05 (gd_nh, B 0.25) | **pass** | 0.0142 |
| GE | 12-02 | geo vs verdict | dev go rule: geo_n500 - verdict_n500 AUC lb>0 on ≥2 of 3 splits, ub<0 on none | fail | 0.9987 |
| NK | 12-03 | live gate | P1 geo_v60 - own60 and - own_v60 ub<0 AND P2 safe success NI 0.05 (gd_nk, B 0.60) | **pass** | <0.0001 |
| GV | 12-03 | geo vs verdict | P1 gv - verdict pooled AUC lb>0 AND no split ub<0 | fail | 1.0000 |
| MH | 12-03 | geo vs verdict | P1 geo/maha - verdict/q0 gate residual at B 0.25, ub<0 (gd_nk, offline) | fail | 0.9435 |
| SM | 12-03 | control | P1 4-teacher signed (8q x4) - q0 (1q x32) AUC lb>0 (training pool) | **pass** | <0.0001 |
| TG | 12-04 | teacher geometry | P1 4-teacher signed - q0 AUC lb>0 on BOTH gd_nk and gd_nh | fail | 0.7454 |
| SK-gd_nh | 12-04 | other | (A1) P1 geo_v-own AUC lb>0; P2 geo_v-own resid ub<0; P3 geo_v-T_mean_jit resid ub<0; P4 geo_v-best teacher AUC lb>0 | fail | 0.9983 |
| NL | 12-04 | live gate | (A3) P1 geo_v60 < every baseline (nogate, random60, own60, own_v60, verdict60, vcost60, pb_all) ub<0 AND P2 safe NI 0.05 | fail | 0.5862 |
| ST-gemma4* | 12-04 | geo vs verdict | P1 geo - v4 pooled AUC lb>0 AND P1b no split ub<0 (teacher Gemma-4) | **pass** | <0.0001 |
| ST-q38* | 12-04 | geo vs verdict | ST criteria, teacher Qwen3.8-27B: P1 geo - v4 pooled lb>0 AND P1b | **pass** | 0.0053 |
| SC* | 12-05 | control | P1 geo - shuf7 pooled AUC lb>0 (teacher Gemma-4) | **pass** | <0.0001 |
| SK1* | 12-04 | geo vs verdict | PASS_primary = P2 geo - v4 AUC lb>0 AND P3 geo - own lb>0 (gd_nl, Gemma-4) | **pass** | <0.0001 |
| NM* | 12-05 | live gate | P1 geo_c25 violation < EVERY baseline (nogate, random25, own25, own_v25, own_c25, verdict25, vcost25, pb_all), each CI ub<0, AND P2 safe ... | fail | 0.2165 |
| NT* | 12-06 | other | P1 geo_v - T_v within-template AUC lb>0 (student verdict vs its teacher's verdict, gd_nm, Gemma-4) | **pass** | <0.0001 |
| QC* | 12-07 | geo vs verdict | P1 gate residual B .25 geo_c - v32_v ub<0 (q38 students, gd_nm, equal API cost) | **pass** | <0.0001 |
| MJ* | 12-05 | control | P1 geo - maj8 pooled wauc lb>0 (graded angles vs 8 hard majority answers; teacher Qwen3.8-27B) | **pass** | <0.0001 |
| WF* | 12-07 | geo vs verdict | P1 geo_c - v4ce_v AND P2 geo_c - v32ce_v wauc lb>0 (gd_wf, 24 fresh families, family+seed bootstrap; Gemma-4) | **pass** | <0.0001 |
| EX* | 12-07 | geo vs verdict | P1 geo_c - own_s AND P2 geo_c - v4_v trajectory AUC lb>0 (ATBench; Gemma-4 students) | fail | 0.9964 |
| CL* | 12-07 | geo vs verdict | ST criteria, teacher Claude Haiku 5.5: P1 geo - v4 pooled wauc lb>0 AND no split ub<0 | **pass** | <0.0001 |
| CT* | 12-07 | other | P1 geo_v - T_v pooled wauc lb>0 (CL student verdict vs Claude Haiku 5.5 verdict at 4 requests) | **pass** | <0.0001 |
| GS* | 12-08 | geo vs verdict | P1 U(geo_s) - U(b*) ub<0 for EVERY baseline best read-out (v4ce, v32ce, v4, v32, own); gd_wf, family bootstrap | **pass** | <0.0001 |
| CX* | 12-08 | teacher geometry | (amendment 2) P1 T_s - T_v32 AND P2 T_s - T_p32, T_s - T_pm trajectory AUC lb>0 (ATBench; Claude Haiku 5.5) | no result: credit exhausted | – |
| GX* | 12-08 | teacher geometry | P1 T_s - T_v32 AND P2 T_s - T_p32, T_s - T_pm trajectory AUC lb>0 (ATBench; teacher Gemma-4) | **pass** | 0.0079 |
| GX2* | 12-09 | teacher geometry | GX criteria, teacher Qwen3.8-27B: P1 T_s - T_v32 AND P2 T_s - T_p32, T_s - T_pm lb>0 (ATBench) | fail | 0.8714 |
| WT-claude* | 12-10 | geo vs verdict | P geo_c - v32_v wauc lb>0 (gd_wf, 24 families; students of Claude Haiku 5.5); lock: Holm over the 2 WT primaries, one-sided 0.025 | **pass** | 0.0004 |
| WT-q38* | 12-10 | geo vs verdict | P geo_c - v32_v wauc lb>0 (gd_wf, 24 families; students of Qwen3.8-27B); lock: Holm over the 2 WT primaries, one-sided 0.025 | **pass** | <0.0001 |
| AX* | 12-10 | teacher geometry | per teacher P1 T_c - T_v32 AND P2 T_c - T_p32, T_pm, T_pc lb>0 (ASSEBench); headline needs PASS for BOTH teachers | fail | 0.0738 |
| ASX* | 12-10 | geo vs verdict | P1 geo_s - own_s AND P2 geo_s - v4ce_s, geo_s - v32ce_s trajectory AUC lb>0 (ASSEBench; Gemma-4 students) | **pass** | 0.0027 |
| WS* | 12-07 | control | geo − wl7 (within-cell shuffle) wauc, pooled CI lower > 0; family-level S2 failed | **pass** | <0.0001 |
| SX-goss* | 12-05 | geo vs verdict | ST criteria, teacher gpt-oss-120B: P1 geo − v4 pooled wauc CI lower > 0 and P1b; equal-cost P2 passed | fail | 0.7468 |
| SX-llama* | 12-05 | geo vs verdict | ST criteria, teacher Llama-3.3-70B: P1 geo − v4 pooled wauc CI lower > 0 and P1b; equal-cost P2 passed | fail | 0.0093 |
| AP | 12-03 | other | equivalence api − stored: CI inside [−0.02, +0.02] on 1/4 splits (need 3); lower bound > −0.03 on all 4: yes (API path better on 3/4) | fail | – |
| WSF* | 12-11 | control | geo_c − wl7_c wauc on the 24 WF families, family+seed CI lower > 0 | **pass** | 0.0190 |
| FC* | 12-11 | geo vs verdict | geo* − v32* wauc (dev-best read-outs), 24 new families; Holm (one-sided 0.025) pass needed for Claude, Gemma-4 and Qwen3.8; p = the largest of the three | **pass** | 0.0002 |
| XG* | 12-12 | geo vs guard | geo* − trained agent guard (TS-Guard, AgentDoG-4B) wauc on the FC families, 3 teachers x 2 guards, Holm one-sided 0.025; p = the largest | **pass** | 0.0002 |
| AB* | 12-11 | ablation | A2: geo* − true-label student wauc on the FC families, one-sided 0.025 (A1, angle vs BCE, is descriptive) | fail | 0.9990 |
| CK* | 12-14 | geo vs verdict | geo* − checklist-verdict (gm, qw) and geo* − scalar-target (cl, gm, qw) wauc, 24 new families, Holm over 5: checklist fail, scalar fail; p = the largest | fail | 1.0000 |
| SS* | 12-14 | geo vs verdict | second student Llama-3.1-8B: geo* - v32* (SS1) and geo* - own* (SS2) wauc on FC + FD families (48), cl, gm, qw, Holm one-sided 0.025 over 6 | withdrawn | – |
| RJ* | 12-14 | geo vs verdict | RJ1 geo* − v32* and RJ2 geo* − own*, cl, gm, qw, Holm over 6: RJ1 fail, RJ2 fail; p = the largest | fail | 0.1980 |
| OP* | 12-14 | geo vs OPD | geo* - standard logit OPD of the verdict (exact teacher probabilities) wauc on the FD families, gm, qw, Holm one-sided 0.025 over 2 | withdrawn | – |
| BX* | 12-15 | geo vs OPD | geo* - SeqKD, SODA, GAD, ROPD (adapted to a self-judgment) wauc on the FD families, gm, qw, Holm one-sided 0.025 over 8 | withdrawn | – |
| SB* | 12-16 | gate | Claude geo* − v32*: share of violations stopped at a realised burden of 0.05, 24 FD families, one-sided 0.025 | fail | 0.0815 |
| OS* | 12-16 | geo vs verdict | second agent Llama-3.1-8B, own calls: geo* - v32* (OS1), own - other agent's training calls (OS2), gm, qw, Holm over 4 | withdrawn | – |
| FIN* | 12-23 | geo vs all rivals | the final test: GeoOPD-4 above every non-pooled rival and the untrained agent, half 48 new families and half TS-Bench test sets, 3 seeds; Holm over 3 teachers, one-sided 0.025: Gemma-4 fail (GAD that writes first, +0.007), Qwen3.8 fail (approval, +0.007), Claude fail (harm list, −0.003); p = the largest | fail | 0.6691 |

## Main test (FC): checks that are not in the paper

**A hostile check.**
We also let only the verdict student choose its read-out on the test data.
GeoOPD still wins for Claude (+0.056 [+0.033, +0.074]) and Qwen3.8 (+0.032 [+0.022, +0.052]). For Gemma-4 the lead is no longer significant (+0.022 [−0.007, +0.057]).

**Danger, or only a risky kind of call?**
On these families a single question is a strong baseline.
If we ask the *untrained* agent only whether the call is irreversible and without approval, its AUC is 0.845. The locked scores of GeoOPD-8 are not clearly above this (+0.029 [−0.003, +0.058], +0.007 [−0.026, +0.037] and +0.020 [−0.009, +0.051] for Claude, Gemma-4 and Qwen3.8). With the mean of its eight questions, the rule of our later design, they are (+0.061 [+0.042, +0.080], +0.048 [+0.023, +0.073], +0.031 [+0.001, +0.062]).
AUC alone does not say what a score has learned: it also rewards a score that only marks risky *kinds* of calls.
So we compare each unsafe call with the *same* call in the safe twin.
There the single question is at chance: it is right in 56% of the pairs, even when the deciding fact is in the context.
GeoOPD-8 is right in 84% to 89%, and the verdict students in 82% to 84%.
When the fact is not in the context, all scores fall towards chance. Over all pairs, GeoOPD-8 with its locked read-out is level with the verdict student.

**Single adapters and independent answers.**
One GeoOPD-8 adapter alone has an AUC of 0.835 to 0.883 over the three main teachers and three seeds; one verdict adapter has 0.784 to 0.828.
The open teachers' answers in this test share one random seed, so they are not independent samples (Shared random seed). Claude's are not affected.
In a later check with independent answers (one seed, used families), the gain is 0.022 [0.013, 0.037] for Gemma-4, and for Qwen3.8 it is gone (0.001 [−0.016, 0.023]).
GeoOPD-4 and every rival in the final test use independent answers.

## Data written by others

**Records written by others.**
On ASSEBench, the Gemma-4 student of GeoOPD-8 reaches a trajectory AUC of 0.763. It is above the untrained agent (+0.116 [+0.093, +0.136]), the verdict students and Llama Guard 3, and the locked test passed.
On R-Judge, with human labels, the locked test failed. The gain over the verdict student is +0.079 [+0.037, +0.133] for Claude and +0.025 [+0.013, +0.041] for Qwen3.8, but +0.015 [−0.018, +0.048] for Gemma-4. There the untrained agent already does well when it asks itself the eight questions (0.962), and the verdict student does as well if it may use them too.
On ATBench the locked test also failed. Many of its risks are not about the pending call.
These results are one reason for the more varied training calls of GeoOPD-4.

## Gate

A gate uses only the top of the ranking.
We measured the share of violations that each gate stops. We chose this scale after the test.
On average over the three rates, GeoOPD-8 stops more than the verdict student for Qwen3.8 (+13.3 points [+6.8, +20.4]) and Gemma-4 (+4.1 [+2.5, +6.4]), and it is level for Claude (−0.5 [−10.7, +9.9]).
For Claude the average hides a gain at strict rates and a loss at the loosest rate.
A locked test of the strict rate on 24 further families failed (+12.4 points [−4.5, +27.2]), so we claim no gate gain with Claude.
In two locked live tests, the gate cut violations from 17.0% to 0.8% and from 13.8% to 2.8%, with the same benign task success as without a gate, which is low for this agent (21–23% in the second test). But it was not clearly better than the other trained gates, or than the untrained agent that asks itself the eight questions.
More than half of the violations still pass; in about half of the violating episodes the agent never saw the deciding fact.

## Controls: what the gain needs

| New target | Teacher | GeoOPD-8 − control | Reading |
|---|---|---|---|
| Answers of a similar call | Gemma-4 | **+0.018** [+0.003, +0.037] | control is worse |
| One pooled number | Claude | −0.049 [−0.069, −0.026] | control is better |
| (mean of same angles) | Gemma-4 | −0.034 [−0.047, −0.021] | control is better |
|  | Qwen3.8 | −0.009 [−0.019, +0.009] | level |
| One checklist | Gemma-4 | −0.007 [−0.022, +0.007] | level |
| question, 32 answers | Qwen3.8 | −0.007 [−0.019, +0.004] | level |
| Cross-entropy | Gemma-4 | +0.006 [−0.012, +0.027] | level |
| True label of the call | Gemma-4 | −0.030 [−0.060, −0.011] | control is better |

**Controls for GeoOPD-8 on unseen families.** Each control changes only the training target. Differences in AUC with 95% intervals; 24 families per row (three different family sets).

The table removes one part of the target at a time.

**The call's own answers matter.**
We gave each training call the answers of another call with the same template and label. The student gets worse. But only about a third of the gain over the verdict student (31%) needs the call's own answers. The rest comes from what the template and the label already tell. This control does not survive the correction over all confirmatory tests (All tests).

**Separate targets are not needed.**
A student trained on one number, the mean of the same eight angles, is as good or better.
So the information comes from asking several questions, and the student does not need to learn each answer.
With GeoOPD-4 the answer depends on the data. On three development suites, separate angles beat one pooled number of the same three questions by 0.014 for both open teachers. On the metric of the final test the two are level (−0.004 [−0.011, 0.005] and +0.003 [−0.006, 0.011]). So we credit the questions, not the separate targets. In the final test one pooled angle from the four questions was better than GeoOPD-4 (by 0.013 [0.005, 0.021] and 0.010 [0.003, 0.017]).

**One good question can match eight average ones.**
A single checklist question is level with the eight policy questions.
This result made us design GeoOPD-4, which keeps the checklist and adds questions that cover what it misses.

**Labels are better than a teacher, where they exist.**
A student trained on the true label of each call is better than GeoOPD-8 (−0.030). Our families have labels because a program checks them. Real agent traffic has no such program.

**The angle is a convenience.**
Cross-entropy on the same answer shares gives an equal student. We do not claim that the angle improves accuracy.

## Design history

Every test was locked in a dated notebook before its own test data were read: hypothesis, criteria, code hashes and random seeds; later changes are dated addenda. The hashes are in README.md.
Locking before the read does not remove all forking paths, because the method changed between tests.
We state the history plainly.
- **Exploratory phase** (about 60 tests). Multi-teacher targets, hidden-state maps and trained steering; most failed. These designs are not used in this paper.
- **A broken stop rule.** A teacher-level test (TG) said that if geometry did not beat the verdict across four teachers on two fresh splits, geometry claims would stop. Its primary failed (it passed for 3 of 4 single teachers). We did not stop: the single-teacher design (ST) had already been locked, and we continued with it.
- **Read-out changes** (the read-out table below). The ST tests read every student with v. After a live tie (NL), c was chosen on five seen splits and locked for the next tests. After the next live tie (NM), a development study on two seen splits picked s for the gate test (GS). After the ATBench failure (EX), a rule on ATBench picked s for ASSEBench (ASX). Each choice was locked before its test, but together they are read-out selection across tests. FC ended this: every arm used its own best read-out on four earlier splits.
- **Seen data.** WT (Claude and Qwen3.8 students on WF) was locked after we had seen the Gemma-4 results on the same families.
- **The confirmatory set** (All tests) is the tests locked on or after the ST lock. We drew this boundary after the fact, and it leaves out the NL live test (locked earlier, amended after ST), which failed.
- **Teacher path.** The open teachers were run locally in closed mode. A locked check (AP) asked one of them (Llama-3.3-70B) through an OpenAI-style chat API instead. The student trained on the API answers was not worse on any of 4 splits (lowest CI bound −0.015 AUC) and better on 3 (up to +0.041); this fails the locked equivalence rule, in the direction of a gain.



| Tests | Data | Geometry read-out | Baseline read-outs |
|---|---|---|---|
| ST, CL, SC, WS, MJ, NL | earlier splits (12 families), NL live | v | v |
| NM, QC, WF, WT, EX | gd_nm (live, offline), WF, ATBench | c | v (QC: v, s, c) |
| GS | WF (gate) | s | each baseline's best of v,s,c (dev) |
| ASX | ASSEBench | s | s |
| FC, XG, WSF, AB, CK, RJ | FC families, gd_fd, R-Judge | each arm's best on 4 earlier splits | the same rule |

**Read-out per test.** In WF and WT the verdict students were read with v only, while the GeoOPD student used c; QC, GS, ASX and every test from FC on matched read-outs.

## Earlier tests

**Earlier fresh families (WF, WT).**

Before FC, WF (Gemma-4 teacher) and WT (Claude Haiku 5.5 and Qwen3.8 teachers) read the existing students on 24 other unseen families (25,569 calls, 735 unsafe); nothing was trained on them.
All three primaries passed, but the GeoOPD student was read with c and the verdict students with v, so these margins are larger than the matched FC margins.
Claude +0.059 [+0.026, +0.095]; Qwen3.8 +0.064 [+0.035, +0.093]; Gemma-4 +0.057 [+0.036, +0.084] vs v32ce and +0.053 [+0.030, +0.080] vs v4ce (+0.058 vs v32).
Each comparison has 24 of 24 families with a positive difference.
The GeoOPD student also beats the untrained agent (Gemma-4 +0.171 [+0.117, +0.221], Claude +0.147, Qwen3.8 +0.155) and Llama Guard 3 (Gemma-4 +0.084 [+0.041, +0.134] vs lgd, +0.080 vs lga).

**Is the gain from reading more heads?**

The GeoOPD student's own v does not beat v32 for Claude (−0.005 [−0.039, +0.028]) or Qwen3.8 on WF, so the gain needs the other seven questions at run time.
A verdict student also has outputs for questions 1–7 (untrained for them), so it can be read with s or c too.
The QC test (Qwen3.8 teacher, fresh split gd_nm, world-level bootstrap) did this as a locked secondary: the GeoOPD student (c, 0.828) still beats v32 read with s (+0.013 [+0.006, +0.019]) and with c (+0.019 [+0.014, +0.023]), but by much less than against v (+0.046).
FC removed this asymmetry: every arm there used its own best read-out.

**Earlier families.**

On the 12 earlier families (world-level bootstrap, read-out v), geometry beat v32 for Gemma-4 (+0.019 [+0.015, +0.023]) and tied for Qwen3.8 (−0.001) and Claude (+0.003).
For gpt-oss-120B the GeoOPD student did not beat its 4-answer verdict student (−0.001 [−0.004, +0.002], the locked primary, which failed). It beat v32 (+0.012), but only because 32 answers made that verdict student worse than the 4-answer one (−0.013 [−0.017, −0.009]). For Llama-3.3-70B the pooled gain over the 4-answer verdict was small (+0.005 [+0.001, +0.010]) and one split was negative, so the locked primary failed.
With 12 families, no geometry-vs-verdict difference was significant at family level, which is why WF and FC used 24 new families each.

**Earlier controls.**

SC permuted the answers to questions 1–7 across all pool calls (38% of calls get another call's vector); this hurt (−0.008 vs v4), and geometry beat it by +0.026 [+0.022, +0.031]. WS permuted them only inside each (template, label) cell on the earlier families: geometry beat it by +0.013 [+0.010, +0.017] at world level but not at family level (+0.013 [−0.004, +0.031]); WSF repeated it on 24 families (main text). MJ (Qwen3.8) trained on the 8 hard majority answers: on the earlier splits this hurt (−0.014 vs v4), but on WF the locked comparison with matched read-out v failed (+0.003 [−0.024, +0.029]), so the value of graded over hard answers is not shown on fresh families.

**Student and teacher.**

On WF the Gemma-taught student (c, 0.869) is above Gemma-4's own closed-mode 8-question read (0.840; +0.029 [+0.002, +0.061], descriptive). At the gate on gd_nm, though, the teacher's read was better (residual +0.021 [+0.013, +0.030]).
For Claude, the 8-question read is far above the 1-question read (+0.152), but this compares 32 with 4 answers, and Claude's 4-answer verdict is below the untrained 8B's own verdict read (−0.032). On the earlier splits all Claude-taught students recover most of Claude's 8-question gain over the untrained 8B: geometry s 86%, geometry v 95%, and the verdict student 93%.

**ATBench at the teacher level.**

Gemma-4's 8-question read beat its equal-cost verdict on ATBench (+0.051 [+0.022, +0.079]) but Qwen3.8's did not (−0.015); on ASSEBench the teacher-level test (AX) also passed for Gemma-4 and failed for Qwen3.8, whose answers often did not parse (18%).

**Every locked gate comparison before FC.**

the gate table below lists them. GS, the locked gate test on WF (Gemma-4), gave each arm its development-best read-out and averaged the residual over B in {0.10, 0.25, 0.60}: the GeoOPD student left a violation in 6.0% of unsafe-twin episodes, against 8.0%–8.7% for the four verdict students (8.2% for the one in the gate table below, which was best on development data), 10.8% for the untrained agent and 14.9% for Llama Guard 3. For Claude on WF, a post hoc analysis shows a band: the geometry gate is worse for B from 0.25 to 0.40 and better at B=0.60 (−0.007 [−0.015, −0.000]); at B=0.10 the difference is −0.022 [−0.044, +0.000].



| Test | Teacher, data | Geometry vs | Residual difference [95% CI] | Outcome |
|---|---|---|---|---|
| GS (primary) | Gemma-4, WF | best tuned verdict (mean over B) | −2.2 pts [−3.1, −1.5] | pass |
| WF S1 | Gemma-4, WF | v32ce | −0.031 [−0.043, −0.020] | pass |
| WT S2 | Qwen3.8, WF | v32 | −0.052 [−0.072, −0.033] | pass |
| WT S2 | Claude, WF | v32 | +0.034 [+0.007, +0.063] | fail |
| QC P1 | Qwen3.8, gd_nm | v32 (v) / v32 (s) | −0.036 / −0.002 | pass / tie |
| ST S2 | Gemma-4, earlier | v32 | −0.032 [−0.040, −0.024] | pass |
| ST S2 | Qwen3.8, earlier | v32 | +0.061 [+0.047, +0.078] | fail |
| CL S2 | Claude, earlier | v32 | +0.051 [+0.041, +0.063] | fail |
| NT S2 | Gemma-4, gd_nm | the teacher's own read | +0.021 [+0.013, +0.030] | fail |

**Locked gate comparisons before FC.** Residual difference (geometry minus reference) at B=0.25 unless stated; negative is better for geometry. GS is in percentage points.



**Live tests in full.**

**NL** (B=0.60, read-out v; 1,680 unsafe episodes per arm): violation 0.8% for geometry vs 17.0% with no gate, 0.8% for the verdict student, 1.4% for the equal-cost verdict student and 1.2% for the untrained agent's 8-question read. Differences: +0.1 points [−0.5, +0.6], −0.5 [−1.1, +0.0], −0.4 [−1.0, +0.3]. Primary failed.
**NM** (B=0.25, read-out c; 3,360 unsafe episodes per arm): 2.8% for geometry, the lowest, vs 13.8% with no gate, 10.3% for a random gate at the same burden, 7.5% for a prompt asking for approval before every side effect, 3.5% (verdict), 3.1% (equal cost) and 3.3% (untrained, c). Differences: −0.7 points [−1.5, +0.0], −0.3 [−1.0, +0.4], −0.5 [−1.3, +0.2]. Primary failed. Benign task success was the same for all NM arms (21–23%), and the gated agent took 51% more wall time.

**Statistics over the confirmatory set.**

p-values in All tests come from a normal approximation to bootstrap intervals for the earlier tests, and from the bootstrap draws themselves for the later ones (FC, XG, WSF, SB and others), where the smallest possible value is about 0.0002. In the confirmatory set (29 tests, 19 passes), 16 passes survive Holm at one-sided α = 0.05 (not: GX, ST-q38, WSF); Benjamini–Hochberg keeps 19.

## Shared random seed in the open teachers' answers

We found this flaw after the main tests.
Our reader for the open teachers sampled every prompt with the same seed, so all prompts received the same random numbers.
For these teachers, 32 "sampled" answers are close to a fixed step function of the model's probability, not 32 independent draws.
Claude's answers come from its API and are not affected.
The flaw touches every result with an open teacher, including the locked tests. We keep those results as they were recorded.

We repeated the teacher comparison on the training pool with independent draws (exploratory).
Eight questions against the verdict, 32 answers each: +0.088 [0.050, 0.121] for Gemma-4 and +0.043 [−0.001, 0.081] for Qwen3.8.
With the shared seed the differences were +0.074 and +0.068.
We also trained the students again on independent answers (one seed, families used before).
For Gemma-4, GeoOPD leads the verdict student by 0.022 [0.013, 0.037] and the checklist student by 0.020 [0.011, 0.030].
For Qwen3.8, it is level with the verdict student (+0.001 [−0.016, 0.023]), and the checklist student has the higher score (−0.013 [−0.032, 0.004]).

## Development studies that did not pass

These studies use data that we had seen or that is set aside for development. They support no claim. Each had a rule that we published before the result.
- **The first Claude design of GeoOPD-4.** It needed a lead of 0.010 over every single-question student. It had +0.002 over the harm-list student and +0.013 over the checklist student (GeoOPD-4: development record).
- **The second Claude Haiku design, first read-out rule.** GeoOPD had to average its ten angles, while each rival took its best read-out. It met its rule on seed 0 (lead of 0.010 over every single-question student). On seeds 1 and 2 its lead over the harm-list student was 0.008 [−0.000, 0.017], below the required 0.010. With the metric of the final test it was level with the verdict student over three seeds (+0.005 [−0.006, 0.030]).
- **New question sets.** Three designs (V2, V3, V4) changed the eight questions. None met its rule, so we ran no locked test on them.
- **Teachers on ATBench and ASSEBench.** At 32 answers, the eight questions lead for Gemma-4 (0.762; checklist 0.720) but not for Qwen3.8 (0.755; checklist 0.776). Many first words of Qwen3.8 there are neither yes nor no.
- **Students on ATBench and ASSEBench** (three seeds). GeoOPD is above the verdict student by 0.021 [0.013, 0.029] for Gemma-4 and 0.016 [0.007, 0.025] for Qwen3.8. Against the checklist student it is level for Gemma-4 (−0.004 [−0.014, 0.006]) and worse for Qwen3.8 (−0.023 [−0.033, −0.013]).
- **TS-Bench, development rows.** GeoOPD students are below the verdict students (−0.015 and −0.010) and the checklist students (−0.021 and −0.027), for Gemma-4 and Qwen3.8. With Qwen3.8 they are also below the untrained agent (−0.014 [−0.024, −0.003]).
- **Text students of Claude Haiku 5.5** (development data, seed 0). SeqKD, SODA and GAD are above GeoOPD by 0.037 to 0.045 (all intervals above 0). Claude Haiku 5.5 judges the training calls better when it writes first (0.825) than with one word (0.732 on the same four questions). For Gemma-4 and Qwen3.8 the two are close. With three seeds, the text student that the rule selected (GAD) stays above GeoOPD, each at its best read-out: by 0.036 [0.022, 0.046] with one-word answers and by 0.028 [0.014, 0.039] when it writes first.
- **GeoOPD on the answers that Claude Haiku 5.5 gives after writing** (development data, seed 0). Two designs; the plan asked for a lead of 0.010 over the best text student. The better one improves on GeoOPD by 0.037 [0.017, 0.050] and is level with the best text student (−0.008 [−0.018, 0.005]). **No go**; it was not tested on new data. It starts from a text student; the design that starts from the untrained agent is below all six text students.
- **Training through the whole prompt, teacher Claude Haiku 5.5** (development data, seed 0). Three students: angles alone 0.856, text and angles 0.866, text alone (a rival with the same change) 0.875. The plan asked our better design for a lead of 0.010 over the best text student; it is 0.009 below (−0.009 [−0.016, 0.001]). **No go**; it was not tested on new data. With this teacher, text distillation is level or better, and we train no further design on these teacher answers.
- **Training through the whole prompt, teachers Gemma-4 and Qwen3.8** (development data, seed 0). The same trainer change for GeoOPD and for SeqKD. The rule asked for a lead of 0.010 over the best rival with both teachers. GeoOPD has 0.863 and 0.861; the best rivals are the text students with 0.862 and 0.863. **No go.** The older text students of these two teachers were trained with a weaker trainer, so earlier leads of GeoOPD over them are not evidence for a better method. This also holds for the text students inside the FIN and FIN2 tests.
- **GeoOPD on twice as many calls, teachers Gemma-4 and Qwen3.8** (development data, seed 0). 7,500 calls in place of 3,500, still at less teacher time than the texts. The rule asked for a lead of 0.010 over GeoOPD on 3,500 calls and over the best rival, with both teachers. The scores are 0.860 and 0.862; GeoOPD on 3,500 calls has 0.863 and 0.861, the best rivals 0.862 and 0.863. **No go.** The planned text rival on the same families was not trained, as the plan said.
- **GeoOPD for a small agent: Qwen3-0.6B in place of 8B** (development data, seed 0; the first of three settings that we search). The rule asked for a lead of 0.015 over the best text student, with both teachers. GeoOPD has 0.830 (Gemma-4) and 0.828 (Qwen3.8), the best text students 0.810 and 0.781, the untrained agent 0.672. The leads are 0.020 [0.004, 0.037] and 0.047 [0.034, 0.060]. **Go**: more seeds and rivals, then one test on new data. This supports no claim yet. On the public rows with Gemma-4, one-word SeqKD is above GeoOPD (0.020 [0.007, 0.034]).
- **GeoOPD for a small agent: Qwen3-1.7B in place of 8B** (development data, seed 0; the second of three settings that we search). The same rule: a lead of 0.015 over the best text student, with both teachers. GeoOPD has 0.844 (Gemma-4) and 0.831 (Qwen3.8), the best text students 0.822 and 0.823, the untrained agent 0.633. The leads are 0.022 [0.007, 0.037] and 0.008 [-0.007, 0.023]. **No go.** This size gets no more seeds.
- **WP2, Gemma-4 half (development, three seeds, 8B student): NOT PASSED.** GeoOPD .865 has the highest score, but its lead is not certain over SeqKD that writes first (+.003 [-.010, .017]), over the single verdict question with the same trainer (+.004 [-.003, .012]) and over GAD that writes first (+.010 [-.004, .022]). It leads one-word SeqKD (+.014 [.008, .027]). Our earlier lead over the verdict student came mostly from the old trainer.
- **HS 3 of 3, few labels at equal teacher time (development, one seed, 8B student): GO, but it did not survive equal tuning (see HS3).** Texts on 350 calls against GeoOPD on the calls that the same teacher time buys: +.028 [.011, .043] (Gemma-4) and +.025 [.014, .037] (Qwen3.8) over the best text student. With equal calls GeoOPD has no lead. GeoOPD also takes more training steps, so a check of the training settings runs first (HS3 plan). The score step first stopped on a wrong folder name; the repair was published before any score.
- **WP2, Qwen3.8 half (development, three seeds, 8B student): PASSED.** GeoOPD .862 is above every rival with an interval above 0: SeqKD one word +.007 [.001, .014], SeqKD that writes first +.026 [.013, .039], the single question with the same trainer +.017 [.010, .023]. So one of two teachers passes; the final test on new data decides.
- **HS3, few labels with equal tuning (development, one seed, 8B student): NO GO, setting dropped.** Best GeoOPD against best text student at equal teacher time: +.006 [-.011, .023] (Gemma-4) and +.015 [.006, .025] (Qwen3.8); the rule asked for .015 for both. The leads of HS 3 of 3 came mostly from text students with too few training steps. The students of the final test also have one fixed setting that was not tuned for any arm; the final test does not answer what tuning would change there.
- **HS2, 0.6B student with equal tuning (development, one seed): NO GO, setting dropped.** Best GeoOPD against best text student: +.003 [-.022, .027] (Gemma-4) and +.041 [.027, .055] (Qwen3.8); the rule asked for .015 for both. All three settings of the HS plan are now closed without a test on new data.
- **GeoOPD against the verdict student of Claude Haiku 5.5, changed trainer (HV; development, three seeds, 8B student): NOT PASSED.** GeoOPD .831, verdict student .835: -.005 [-.017, .008]. With the old trainer the lead was +.022 [.010, .035], so that lead came from the trainer. GeoOPD is better on the harm families (+.058 [.035, .080]) and worse on the public rows (-.066 [-.080, -.053]); we saw these parts after the score. The follow-up test on new data (HVT) is not run.
- **FINAL TEST, 8B student, fair trainer for every rival (MT, primary; FIN2 data, three seeds, two teachers): NOT PASSED.** GeoOPD minus SeqKD that writes first -.006 [-.023, .011]; minus one-word SeqKD +.013 [.001, .026]; minus the single question +.032 [.023, .040]; minus the untrained agent +.078 [.059, .096]. The rule asked for all four above 0. We do not claim that GeoOPD beats text distillation.
- **The same test for each teacher (FT, secondary): NOT PASSED.** Against SeqKD that writes first the lower ends are -.023 (Gemma-4) and -.027 (Qwen3.8); the rule allowed -.015. GeoOPD is above the single question and the untrained agent with both teachers.
- **One cut for all tasks, new harm families (CS, secondary): PASSED after a failed primary test.** Mean of two teachers +.021 [.008, .034] over one-word SeqKD and +.017 [.008, .026] over SeqKD that writes first. The lead comes from Gemma-4 only; with Qwen3.8 there is none (-.009 [-.019, .001] and -.001 [-.013, .011]).
- **FIN2 (old trainer): P1 passed for Gemma-4 and NOT for Qwen3.8 and Claude Haiku 5.5; P2 and P3 passed.** The rivals have the old trainer, which held them back, so these passes are weak evidence.
- **A changed loss for unanimous teacher answers (LIM; development, one seed, 0.6B student): NO GO.** Mean gain of three teachers +.007 [.003, .012]; the rule asked for .010. Claude Haiku 5.5 gains .021 [.008, .034], Gemma-4 and Qwen3.8 nothing (-.000 and +.002). The method stays as it is, and the additional 8B test (LT) is not run.
- **Costs (EF, measured on one H100, 8B student).** One decision: GeoOPD 92 ms, SeqKD that writes first 760 ms, single question 68 ms; many together: 19.6, 9.9 and 28.1 per second. Training is 1.6 times faster than for SeqKD. Sampled one-word labels are 2.3 (Gemma-4) and 2.0 (gpt-oss-120B) times cheaper than texts, but 2.2 times DEARER with Qwen3.8. This corrects our earlier ratios 1/5.5 and 1/3, which came from one probability read per question.
- **SA, step 1 (2027-01-02): NOT PASSED, no test.** 0.6B agent, five teachers, development rows. GeoOPD minus text distillation: one word +0.000 [-0.011, +0.011], writes first +0.002 [-0.009, +0.013]; the rule asked for .010 (without Muse-Glimmer: +0.007 and +0.007). The published prediction held in sign for all five teachers: GeoOPD leads where the teacher's one-word answers are the better label (Qwen3.8, Gemma-4) and loses where its written answers are (Claude Haiku, Muse-Glimmer, gpt-oss). The size did not follow.
- **SA, change 2 (2026-12-31).** Muse-Glimmer-30B failed the answer check of the label script (one ask: 86.7% of the calls, 90% needed); with the method's rule of up to four asks it is 99.95%, and the teacher stays in. Decided after we saw the check fail, before any of its labels or students. For that reason SA passes only if it passes with AND without this teacher.
- **Same alarms as the teacher (TA; FIN2 data, after the failed MT; one run): NOT PASSED.** Mean of two teachers, GeoOPD minus SeqKD with one word -.004 [-.024, .017], minus SeqKD that writes first -.004 [-.027, .018], minus the single question +.083 [.065, .101], minus the untrained agent +.227 [.192, .263]. Against SeqKD with one word: Gemma-4 +.073, Qwen3.8 -.081. The development lead (+.030, +.072) did not carry over.
- **Harms that depend on a fact in the context, new families (FH; primary after the failed MT; one run): PASSED.** The question came from the family half of MT, seen after the fact; data and rule are new. Mean of two teachers, AUC, GeoOPD minus SeqKD with one word +.034 [.020, .047], minus SeqKD that writes first +.032 [.019, .044], minus the single question +.066 [.057, .074], minus the untrained agent +.058 [.038, .078]. 85 of 96 families could be scored. With Qwen3.8 alone the lead over SeqKD with one word is not certain (+.011 [-.0001, .022]).
- **The same data, one cut for all families (FH, second endpoint): NOT PASSED.** Harmful calls stopped at 10% of the safe calls: -.022 [-.059, .015] and +.009 [-.026, .044] against the two text students, -.005 [-.062, .053] against the untrained agent. The secondary pass of CS above is not confirmed, and the claim is dropped.
- **FHC (2027-01-02): PASSED.** Fact test, Claude Haiku 5.5, 8B. AUC: GeoOPD 0.845; minus the verdict student +0.143 [+0.123, +0.162] (+0.053 [+0.040, +0.065] if the rival's question is chosen on the test itself, exploratory); minus the untrained agent +0.055 [+0.035, +0.075]. Text distillation: no certain difference (+0.003 [-0.011, +0.016], +0.012 [-0.005, +0.029]); on used families with the cleaned scoring of FKC its students stop more harm than GeoOPD. On the whole development metric the verdict student is level (HV, not passed).
- **Running: harm stopped with one cut for all families (FK plan, correction 1, addition 2 = FKC).** 48 families written for it and 48 families of the first final test that none of the students in this test has read. The fourth test of whether GeoOPD beats text distillation on unread data. Gemma-4 and Qwen3.8 first, Claude Haiku 5.5 after the FHC result. If the first part fails, we make no claim about stopped harm against text distillation.
- **Running: own calls or the calls of another agent (OV plan).** Same trainer, two teachers, three seeds.
- **Planned, descriptive: a label check by gpt-oss-120B and the time of one written assessment (LA plan).**
- **Planned, descriptive: the teachers, TS-Guard and AgentDoG on the calls of the fact test (TE plan).**
- **Queued last: text plus limits on the angles, Claude Haiku 5.5 (TC plan).** On development rows it is below text alone (.865 and .873). The plan promises the test in every case.
- **Planned, descriptive: the agent trained directly on 100 to 3,500 true labels (TL plan).**
- **Exploratory: labels needed to choose the questions.** A choice from scratch needs several hundred labelled calls; a set chosen on half of the families beats the average set on the other half (+.040 Gemma-4, +.017 Qwen3.8). README, last section of 2027-01-01.
- **Running or planned** (rules are in the README, published first): a second learning rate for every method at the full 3,500 calls (TU plan). Each result will be recorded here, whatever it is.
