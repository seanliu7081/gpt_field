# V2 run 003 (verified), V3 across fifteen runs, and the next step (2026-11-11)

Scope. Part 1 (sections 1 to 8): `runs/foundation_vision_harness_V2_t04_can_obstacle_003` (Codex's V2 revision `evidence_recovery_r3`, T04 can-obstacle scene, 2026-11-09 19:59 UTC). Part 2 (section 9): the fifteen `foundation_vision_harness_V3` runs Codex launched afterwards, across four revisions. Part 3 (section 10): the next step. Everything was derived from saved logs, arrays and each run's frozen source. No simulator, model or GPU was used.

How this was made, and its limits. Six analysts dissected run 003 independently and all returned. Three later rounds of agents (verifiers, then V3 analysts) hit the account's usage limit before returning; the last round left most of its work on disk (one complete report, result files, tables), which I read, cross-checked against each other and against my own tables, and completed with my own scripts. Section 11 says exactly what was independently reproduced and what was not.

---

## 0. Bottom line

**Run 003 (V2) ended `blocked` at 208 s with 0 grasps, and nothing physical happened.** The arm moved 4.9 cm sideways at 25 cm height, never came closer than 27 cm to the target mug, closed the gripper 0 times, and the evaluator recorded 0 forbidden contacts. Every "block" in the run was a harness prediction. The terminal cause was a bookkeeping bug (a wall-clock scene expiry was de-duplicated as if it were a geometric blocker). Three deeper mechanisms each prevented progress independently and would have remained after that fix:

1. **A permanent slow mode.** All 51 executed steps ran under the "stale scene" rule, because perception needs 4.4 to 7.4 s to publish a frame and the freshness threshold is 5 s. Commands were capped at 5 mm and the robot moved at 1.6 mm/s. The first command after every model call also saw a scene whose age included the model's latency, so any call longer than about 15 s produced an expired scene.
2. **The obstacles that vetoed the approach were the robot's own upper arm.** Every conflict point behind the three vetoes is an external-camera pixel on the robot, which DA3 places 27 to 33 cm too near (shoulder, base) or 8 to 10 cm too far (hand links), or in one case a wall pixel touching the robot's silhouette that DA3 places 1.46 m too near.
3. **The one metric grounding was correct and was rejected.** The model's handle pixel, lifted through the external depth, lands 2.4 mm from the true handle. The harness's cross-view test rejected it, as it would reject 73 % of all correct handle pixels on this scene.

Codex's own reports on run 003 are accurate in their numbers (82 of 95 checkable statements confirmed, 10 partly, 0 refuted, 3 unverifiable). They omit the absolute speed, that the vetoing points are the robot's own pixels, that the rejected grounding was right, and that the V2 lineage produced six runs, 78 calls and about 52 minutes of control with zero gripper closures.

**V3 replaced V2 the same evening, and its first revision is the base to keep.** V3 r1 is the obstacle harness's execution core, byte-identical at `3cc84ac`, under a batched protocol with autonomous finish, an advisory depth tool and a self-collision guard. In six r1 runs it always finished and reached raw success in five, in 240 to 358 s. On the one like-for-like clock, reset to first raw success, its two successful T04 runs took 230 and 258 s against the obstacle harness's 305 s. Revisions r2 to r4 (prompting the model for obstacle boxes, then a finer router grid) were slower in every run and no more successful.

**What limits V3 r1, by measured cost:**

- **Placement.** Across 18 mug placements the error to the plate centre has a median of 22.5 mm against LIBERO's 30 mm rule; four of nine T04 runs fail raw scoring on it. The model's aim is biased 20 mm along the camera's depth axis because the depth tool's plate points are biased 28 mm the same way.
- **Model calls the harness could avoid.** In r1, 53 % of model time is visual checkpoints for `held` and `released` that the executor could decide from its own measurements, 24 % is calls forced by stalls and by a gripper-open budget shorter than the fingers need, and 18 % is the depth tool's extra round trips.
- **Contacts in stages nothing checks.** 24 of 30 contact episodes begin in contact-profile motion or gripper actions. The added obstacles were not hit in transit in any run, and the router never planned a detour in 188 transit stages.
- **Holding is not monitored.** Two pots were lost in fast carries and the executor carried on with an empty hand; recovery from a fallen object never worked.

**Recommended next step (section 10).** Freeze r1 and stop the box-and-router line. Measure r1 once with a baseline sweep over all ten official tasks. In parallel fix the executor defects the fifteen runs already price, and test a better metric source for targets offline against truth before perception gets any more authority. Six decisions for you are listed in 10.6.

---

## 1. What happened in run 003

| Item | Value | Source |
|---|---|---|
| Outcome | `blocked`, reason `recovery_exhausted_without_changed_evidence`, at step 61 | `result.json` |
| Online wall / total | 208.39 s / 242.29 s | `result.json` |
| Actions | 61: 51 fragment control steps, 10 observation holds | `trace.jsonl` |
| Model requests | 6: 5 accepted plans, 1 `ProtocolRepairError` | `events.jsonl` |
| Gripper closures / grasp attempts | 0 / 0 | `trace.jsonl` |
| Forbidden contacts (evaluator) | 0 points in 1,587 checks; objects moved 0 mm | `terminal_evaluator_status.json`, `truth_terminal.json` |
| Completed segments | 1 (nominal −Y 50 mm; 47.4 mm path in 39 steps, 2.7 mm final error) | `events.jsonl` `segment_result` |
| Net end-effector displacement | 48.6 mm; height above the table 25.0 cm at start and end | `trace.jsonl` |
| Grip-site distance to the white mug origin | 0.293 m at start, 0.272 m at the end (xy 149 → 102 mm) | `trace.jsonl`, `truth_terminal.json` |
| Source | 362 files unchanged during the run; live tree identical to the launch snapshot at analysis time | `terminal_source_audit.json`, hash check |

**Timeline (online seconds).**

| t | Step | Event |
|---|---|---|
| 0–26.5 | 0 | Call 1 (26.5 s): a coherent 5-segment grasp plan: grounded approach to the handle pixel [174,263] at standoff 0.14 m, then 0.04 m, contact approach, close, lift 9 cm with a `held` checkpoint. |
| 30.6 | 1 | Source binding waited 3.9 s (the scene bound was already 30.7 s old). Grounding of the handle rejected: `contact_depth_crossview_conflict`. All candidates unavailable → handoff. |
| 30.7–45.3 | 2 | Call 2 (14.6 s) rejected by the harness validator: the model put an object on an `observe` checkpoint, which the instructions permit (§6). |
| 45.3–54.0 | 3 | Call 3 (8.7 s, 0 reasoning tokens): the same plan with the object removed: move above the handle, observe. |
| 59.3–65.3 | 4 | Binding wait 5.0 s. First command rejected: `observed_collision_risk`, link5 against "external" points that are robot pixels (§4). Forced refresh, then handoff. |
| 65.3–81.8 | 5 | Call 4 (16.4 s): −Y 50 mm, then an observe move. |
| 87.0–92.5 | 6 | Binding wait 4.8 s for a relative move that never reads the binding. Scene expired (21.5 s old) → forced refresh 5.4 s. |
| 92.5–121.9 | 7–45 | The −Y 50 mm segment: 39 steps, every command capped at 5 mm, 1.26 mm realised per step, 1.6 mm/s. |
| 122–136 | 46 | Next segment (descent toward the handle) rejected: `local_candidate_blocked`, link2/link5 against external points (one robot pixel, one wall pixel at the robot silhouette); two refreshes of byte-identical frames; handoff. |
| 136–151 | 47 | Call 5 (14.8 s): −Y 45 mm with two candidates, then observe. |
| 156–169 | 48–49 | Binding wait 4.8 s. Scene expired (19.8 s) → refresh. Candidate 1 rejected (`unresolved_swept_region`, all eight points robot pixels); candidate 2 selected. |
| 169–177 | 50–59 | Eleven steps: 1.1 mm of motion in total; steps 52–59 are eight accepted null actions (rotation-first option, 0 mm translation). The scene reaches 20.05 s → `scene_expired`; the fingerprint equals step 49's, so no refresh: handoff to the model although frame 59 would have published 4.55 s later. |
| 177.8–203.4 | 60 | Call 6 (25.6 s): the plan returns to plan 1's strategy (lateral move with the jaws rotated, then a grounded observe). |
| 208.4 | 61 | Binding wait 4.8 s; the bound scene is 30.6 s old (model latency + perception). Filter returns `scene_expired` in 11.5 ms without any geometric check; the fingerprint repeats → `blocked`. |

---

## 2. Why it ended: the terminal chain (verified line by line)

- `motion.py:302-304` returns `reobserve`/`scene_expired` whenever the scene is older than `unavailable_scene_s` = 20 s, before any contact or collision assessment (`_contact_key` at 305, `_assess` at 343).
- `executor.py:61-135` builds the recovery fingerprint from `{reason, causes, object, contact_region, view, pixel_patch}` plus the local robot state (tolerances 10 mm, 0.1 rad, 0.05 rad on joints). Scene age and frame id are excluded by design (docstring at 62-67). The expiries at steps 49, 59 and 61 therefore hashed to one key (`42435e…`); the robot moved 0.845 mm between steps 49 and 59 and 0.000 mm between 59 and 61.
- `_recover` (`executor.py:493-523`) refreshes perception once per fingerprint (`recoveries`, line 496). At step 59 the key was already present, so no refresh: `candidate_unavailable`, then `_handoff` (477-491), which adds the key to `failed_segments`. At step 61 the key is in `failed_segments` → `_terminal('blocked', …)` (484-485).
- At step 59 frame 59's job was in flight and published 4.55 s after the handoff (`snapshots.jsonl` revision 17). The handoff instead issued call 6 (25.6 s), and the next bound frame (60) was 30.6 s old at binding.
- `_consume_binding` (`executor.py:270-271`) sets both the immutable `source_scene` and the navigation `scene` to the bound frame, so the stale frame also became the frame the filter aged.

Why bound frames are always stale: `SceneService.submit` (`V1/scene.py:293-304`) stamps a frame with the time of the FIRST submit for that observation object, and that first submit happens before the model call (a cadence-skipped submit still registers the stamp, 303-304). The post-model binding submit (`executor.py:376-379`) reuses it. Measured ages at binding: 30.7, 13.9, 21.5, 19.8, 30.6 s = model latency + about 4.6 s of perception + 0.4 s of saving. With a 20 s expiry, any model call longer than about 15 s delivered an expired first command.

Codex's account of this chain (REPORT.md "为什么提前结束", DEEP_ANALYSIS §1) is correct. Its proposed fix 2 ("the navigation scene takes the latest observation") would not have saved step 61 by itself: the latest frame (59) was also 30.8 s old; a new submit at activation is needed.

---

## 3. Why it was slow: three independent mechanisms

**3.1 The 5 mm slow mode was always on.** `motion.py:308-310`: when scene age > `stale_slow_s` (5 s) the command is limited to `unknown_command_m` = 5 mm. Perception publishes a fresh frame 4.44 to 7.35 s after capture (`snapshots.jsonl`), and the age at the first filter call adds activation overhead, so the age at all 51 dispatched commands was 5.40 to 19.81 s (median 12.4 s). 37 of 39 commands in the completed segment were exactly 5.000 mm. The OSC's steady-state gain under the fitted plant (a = 0.711, b = 0.0732, so b/(1−a) = 0.253) realises 1.27 mm per 50 ms step; measured median 1.256 mm. Independently, `unresolved_nearby_slowdown` (`motion.py:253-257`) would have capped 44 of the 51 steps at 5 mm even with a fresh scene, because robot-pixel "unresolved" points lay within 1.5 cm of the moving links.

| Quantity | Run 003 | Reference |
|---|---|---|
| Commanded translation per step | 5.0 mm (37/39 steps) | H1 transit cap 100 mm |
| Realised translation per step | 1.26 mm median | H1 ≈ 25 mm at full command |
| Speed while moving (steps 8–45) | 1.6 mm/s | |
| Net motion over the run | 48.6 mm in 208 s | H1 T04: 549 actions, two mugs moved, in 287 s of control |

**3.2 Each control step cost 0.77 s.** On the 48 pure control steps (no model call, no wait): period 0.765 s mean (p50 0.69), of which the command filter took 0.505 s (p50 0.455), the simulator step 0.158 s, feedback/recording/status/trace about 0.10 s. The filter is a per-OSC-step convex-hull and KD-tree check over 25 to 45 k points; it doubled (0.32 → 0.58 s) while the perception worker thread was busy, consistent with GIL contention (inferred from timing coincidence, not profiled). The uc7.2 plan's M0 target is 0.05 to 0.06 s per step; H1 spent 0.28 to 0.40 s per step with inline video and per-step PNGs, 0.16 s per action of non-model time by its own summary.

**3.3 Perception waits on the critical path: 57.1 s (27.4 %).** Five source-binding waits (3.9, 5.0, 4.8, 4.8, 4.8 s); the three at steps 6, 48 and 61 (14.4 s) blocked `move_relative` candidates that never read the bound anchor (`_needs_source_binding`, `executor.py:56-58`, is true for any anchor; `_resolve`'s anchor correction at 438 is guarded on the original skill being `move_to_pose`). Seven forced refreshes inside `_recover` cost about 33.8 s, of which about 13.3 s re-processed byte-identical frames (SAM and DA3 cache hits that still took 3.2 s of assembly plus 0.43 s of `npz` saving each). The perception worker's 94.8 s of processing is 19.1 s SAM + 4.1 s DA3 + 4.5 s geometry + 67.1 s of untimed assembly and saving.

**3.4 Model time: 106.7 s (51.2 %) for 6 calls**, mean 17.8 s. The latencies match the H1 latency model (6.6–6.9 s + 0.051 s per reasoning token + 0.007 s per visible token + 0.019 s per 1k input tokens) within −3.5 to +3.0 s, so the service window was normal. Four of the six calls were failure handoffs; one was a validator repair (14.6 s + 8.7 s = 23.4 s, 11 % of the run).

---

## 4. Why it never approached the mug

**4.1 The geometry vetoes were the robot's own arm.** Truth depth was rendered from the robosuite Panda visual meshes at the logged joints and from the LIBERO object meshes at their true poses (the pipeline validates itself: truth-mesh silhouettes overlap the SAM masks with IoU 0.91–0.99).

| Veto | Rule and numbers | What the points are |
|---|---|---|
| Step 4, link5 `observed_collision_risk` | Point from external pixel (290, 6): 36.0 mm outside the link5 hull, inflated by 41.9 mm (3 mm margin + 7.2 mm motion band + 20 mm single-view error + 11.75 mm voxel radius) → "overlap" 5.9 mm | Robot pixel. True depth 1.002 m, DA3 0.735 m (−267 mm). Classified `external` because no SAM robot query existed before step 5 and the point sat 289 mm in front of the FK envelope (`scene.py:228,234`: "foreground" protection). |
| Step 46, link2/link5 `local_candidate_blocked` | Points 6.4 and 10.5 mm outside the hulls, inflated by 29–30 mm | (299, 4) is a robot pixel (−309 mm). (299, 50) is a background-wall pixel 4 px outside the robot's silhouette: true depth 2.53 m, DA3 1.08 m (−1.46 m), which puts a phantom point 6 mm from the link2 mesh. |
| Step 49, link6 `unresolved_swept_region` | Links approached "unresolved" points by 0.13–0.18 mm against a 0.1 mm tolerance | All eight points are robot pixels (+84…+91 mm or −316 mm). The option ladder then accepted eight null actions (0 mm, 0.00015 rad) until the scene expired. |

The self filter cannot work with this depth error: `self` requires DA3 to agree with the FK envelope within 6 mm (`self_surface_band_m`), while the measured DA3 error on robot pixels is +76 to +103 mm (hand links) and −250 to −330 mm (shoulder and base); 0.03 % of robot pixels fall within ±20 mm. Result per frame: 17–41 `self` points (14–30 of them table pixels), 2,028–2,874 robot-pixel points left `unresolved` (the slow-down zones), and 333 / 339 / 129 / 6 robot-pixel points admitted as `external` obstacles at frames 0 / 4 / 46 / 60 (the drop coincides with the model naming a robot target at step 5, which enabled SAM robot queries).

**4.2 The grounding that was rejected was right.** Along the external ray through the model's pixel [174, 263] the true porcelain-mug handle surface is at 0.8152 m and DA3 gave 0.8128 m (−2.4 mm). The lifted point is 2.4 mm from the true handle surface (2.9 mm from the nearest vertex), 66 mm from the mug axis (the handle spans 51–82 mm) and inside the handle's height range. The cross-view test then failed it for two independent reasons, each sufficient:

| Variant of the test | Result | Meaning |
|---|---|---|
| As run: external DA3 point against wrist DA3 | −44.2 mm against a 26.1 mm tolerance: conflict | the logged rejection |
| External DA3 point against the TRUE wrist depth | −98.5 mm: conflict | the 2.4 mm lift error moves the reprojection 2 px off the thin handle onto table background; a single-pixel comparison cannot survive that |
| TRUE handle point against wrist DA3 | −30.6 mm against 25.9 mm: conflict | the wrist depth is wrong on the handle (+26 mm median over all handle pixels) |
| TRUE handle point against TRUE wrist depth | +0.05 mm: agreement | the test logic itself is sound only with exact inputs |

Over all 464 visible handle pixels, the test as run rejects 337 (73 %); with exact inputs it would accept 437 (94 %). After this rejection the model stopped using grounding (plans 3–5 used metric relative moves) and returned to it only in plan 6.

**4.3 What the model was told.** The feedback after each veto carried reason codes, part names, anonymous world points and overlaps, but not that a slow mode existed, not the 5 mm cap, not the scene-age regime, and no free direction. The model's replies ("uncertain arm geometry", "arm-region occupancy", "scene expired") show it understood the labels and could do nothing with them.

---

## 5. How good is the harness's own metric geometry

This matters beyond run 003: the agreed direction takes metric estimation away from the model and gives it to the harness. Measured against rendered truth on this scene (frames 0, 4, 46, 47, 60):

| Surface | External camera (DA3) | Wrist camera (DA3) |
|---|---|---|
| Table surface | no median bias against the visible table surface (+2 and −0.3 mm at frames 0 and 60; +17 to +20 mm against the collision plane objects rest on, which lies 12 mm above the rendered surface); RMS 36–41 mm; depth compressed with slope 0.85–0.87 (near table 2–3 cm too far, far table up to 8 cm too near) | median +52 to +54 mm against the visible surface (+64 to +65 mm against the collision plane); slope 0.3–0.6 depending on pixel selection |
| Object surfaces (frame 0) | can +3, white mug +1, yellow mug +25, plates +23 to +29, red mug −38 mm | can +3, white mug −34, yellow mug +29, red mug −127 mm |
| Robot pixels | +76 to +103 mm (hand links), −250 to −330 mm (shoulder, base); 0.03 % within ±20 mm | fingers +50 to +80 mm (ratio 2.0–2.5) |
| Per-object point clouds | mugs within ~1 cm of the true surface (p50 3.8 and 8.3 mm); plates sink 10–14 mm below the table with 31–34 mm centroid error; the red mug floats 42–46 mm | |
| A model-chosen object pixel lifted by DA3 (the "model points, harness measures" scheme) | 3-D error p50 26 mm, p90 47 mm; 35 % within 20 mm | p50 32 mm, p90 82 mm |
| Affine calibration against the known table plane | object median +14 → −1 mm, lift p50 26 → 19 mm, p90 unchanged (46 mm), robot +103 → +79 mm | destructive (slope 0.28 → lift p50 405 mm) |
| SAM 3.1 masks | IoU 0.91–0.99 against truth silhouettes (mugs, both cameras); the segmentation is not the problem | |

Consequences. V2's constants (20 mm single-view position error, 3 mm collision margin, 6 mm self band, 0.1 mm "deepening" tolerance) are all below the measured noise of every surface class. The crossview arbitration keeps the worse measurements: accepted external table points err −35 mm median (far table, outside the wrist view) while the "disputed" ones (near table, contradicted by the biased wrist) err +20 mm. For the plan's M3 this means: the external camera's DA3 is metric to 2–3 cm on objects and can carry approach authority only with a measured, per-view, per-surface σ; the wrist camera's DA3 must not be used as a metric arbiter on this scene; robot pixels must be owned by FK before any veto; a table-plane calibration helps the external bias but not object-specific offsets.

---

## 6. The model side

- The instructions are byte-identical across calls (984 tokens) plus a 557-token schema and one image pair (642 tokens); input grew only from 3.5k to 7.0k tokens with the harness's feedback evidence. H1's context grew from 7.9k to 87k tokens over 13 calls; this is a real improvement.
- Plan 1 was a complete, sensible grasp plan (approach the upper handle from above with the jaws across the handle, close, lift 9 cm, check `held`). It died on the grounding rejection before any command. Plans 3–5 were repositioning moves written in reaction to harness labels; plan 6 returned to plan 1. Zero grasp attempts.
- Call 2 was rejected by `protocol.py:250-251` ("only held/released checkpoints have an object reference") although the instructions (`client.py:92-95`) say the checkpoint object is the state-check object and "name it when needed", and the schema allows it for every state. Runs 001 (released checkpoint with null object), 002 (parent_id on a robot target, three times, 67 s) and 003 are one class: harness cross-field strictness on auxiliary metadata that rejects a whole response; r3 fixed the first two rules and not its own.
- Hygiene holds: no task or benchmark nouns in the instructions or schema beyond the task sentence and the model's own words; no evaluator data in any context; 0 API-key calls; the images the model saw are byte-identical to the perception raster (the raw observation is their left-right mirror; the harness handles the convention correctly).
- Attribution of the six calls: five lost to harness-side gates (grounding veto, validator, two geometry vetoes, expiry), none to the service, none to a model error. The model's single-candidate segments made every veto a full round trip, which is a protocol-design cost rather than a model mistake.

---

## 7. Codex's own reports, audited

95 checkable statements in `REPORT.md`, `DEEP_ANALYSIS.md`, `analysis.json`, `analysis_geometry.json` and `analysis_detail/*.json` were re-derived: 82 confirmed, 10 partly, 0 refuted, 3 unverifiable. Every timing, count, fingerprint and geometry number reproduces, including the FK residuals (−288.57, −331.45, +103.81 mm), the handle reprojection (−44.21 mm vs a 26.15 mm tolerance) and the 5×5 depth span (26.28 vs 34.77 mm). The partly-correct items: "no SAM robot mask covers the point" is vacuous at frame 4 (no robot target existed yet); "disputed isolation worked" is true of the implementation only (no veto came from disputed points, and no outcome changed); frame 60 was 30.17 s old at publish and 30.60 s at binding, not 30.61; "51 checks passed" names 51 test items whose pass status is not recorded with the run; "even without the bug the speed cannot meet three minutes" is an extrapolation the run's data support but do not prove. Omitted facts: 0.24 mm/s average and 1.6 mm/s moving speed; the gripper never closer than 272 mm to the target; the veto points being DA3 phantoms of the robot's own arm; the rejected grounding being correct; 79 numeric parameters that can veto, scale or terminate motion, of which only the four OSC plant constants (taken from the uc7.2 plan's EXC-0 fit) have a documented measured source; the zero-closure streak across six lineage runs.

---

## 8. V2 against the agreed direction, and the lineage record

**Where V2 stands.** V2 implemented parts of the plan's layers 3–5 (a resident asynchronous SAM/DA3 worker, pixel-to-metre grounding, an FK hull body model, a committed segment queue, honest `finish`/`blocked`, bounded context, no model-written metric obstacle boxes) and skipped layers 1–2 (an equivalence baseline, honest measurement, the fast loop). It inverted the plan's central rule: predicted geometry held veto power over every OSC step, perception waits sat on the critical path, and staleness was treated as motion failure. Of the earlier analysis's shared root causes, R2 (point-only or veto-only geometry), R3 (robot self-surfaces), R4 (vetoes), R7–R9 recur; R1 (model-written metres) persists as the fallback once grounding fails; R6 (honest termination) improved but produced a false give-up.

**The lineage on this scene** (all init 0, seed 7, Astra high):

| Run | Start (UTC) | Duration | Calls | Actions | Closures | Outcome | Terminal class |
|---|---|---|---|---|---|---|---|
| foundation_harness 001 (v1) | 11-07 23:15 | 202 s | 12 | 19 holds | 0 | user stop | geometry veto at start |
| foundation_harness 002 (keypose-2) | 11-08 03:28 | 1,534 s | 21 | 306 | 0 | user stop | self-surfaces as obstacles; perception per step |
| vision V1 001 | 11-09 12:31 | 33 s | 1 | 1 | 0 | blocked | planning budget after 40 configurations |
| vision V2 001 | 11-09 17:15 | 118 s | 1 | 0 | 0 | error | validator |
| vision V2 002 | 11-09 18:14 | 1,053 s | 37 | 176 | 0 | user stop | geometry vetoes + perception stall |
| vision V2 003 | 11-09 19:59 | 208 s | 6 | 61 | 0 | blocked | expiry fingerprint (this report) |
| **H1 T04 reference** | 11-02 23:48 | 402 s wall, 287 s control + 17.5 s plan | 14 | 549 | 2 | raw success (oracle-stopped; strict at terminal false, hold-only) | |

Six H2-lineage runs: 78 calls, about 52 minutes of control, 0 closures, 0 grasp attempts, 0 forbidden contacts (nothing was ever near an object). The two autonomous `blocked` claims (V1 001, V2 003) were both harness-internal conditions, not task impossibility.

---

## 9. V3 across four revisions and fifteen runs

Sources for this section: each run's `result.json`, `trial/trace.jsonl`, truth and evaluator files and frozen `source_at_launch/`; my own outcome table; and the saved work of three agents that analysed the fifteen runs independently of each other (architecture, failures and contacts, outcome audit). Their numbers agree with mine and with each other wherever they overlap.

### 9.1 What V3 is

V3 r1 is the obstacle harness's execution core under a new shell. `agent_speedup_v2_user_check_fragments.py`, `agent_speedup_v2_user_check_routing.py`, `fine_distance_planner.py`, `contact_skills.py` and `action.py` in the r1 snapshot are byte-identical to the frozen obstacle-harness package at `3cc84ac` (now at `/workspace/agent_speedup_v2_obstacle_harness_100mm`, clean). On 339 recorded stage activations V3 dispatches the same first action the obstacle harness's executor would. Around that core V3 adds:

- **A batched protocol.** One request kind; `execute` carries 1–24 segments; `measure`, `finish`, `blocked`. All 259 answers in the fifteen runs were accepted. Context is the current image pair plus six compact summaries: at most 11.3k input tokens per call, against 87k in the obstacle harness's T04 run.
- **Autonomous finish with honest scoring.** Raw success never stops control. Truth is taken at the finish instant and again after ten steps with the gripper command unchanged. The runner's pass rule is the conjunction of raw and strict at both instants (`runner.py:319-324`).
- **An advisory `measure` tool.** SAM/DA3 loaded on first use; a point request returns the world point on the chosen pixel's ray. The answer goes back to the model; nothing gates motion.
- **A RobotGuard.** Joint limits and self-collision of the current and one-step-predicted configuration, per action.

What it removed from V2: the scene service, the per-step point-cloud filter, scene age on motion, source binding and fingerprint recovery, that is, every mechanism that stopped or slowed run 003.

### 9.2 The four revisions

| Rev | Change | Kind |
|---|---|---|
| r1 `astra_tools_r1` | as above | |
| r2 `…_obstacle_map` | +19 lines of prompt telling the model to supply and maintain obstacle boxes and to inflate clearance for the hand, the carried object and estimation error | prompt pressure toward model-written metres |
| r3 `…_grid5mm` | router grid 20 mm → 5 mm (edits the shared fragments and routing modules in the main tree) | tuning |
| r4 `…_grid1mm_uncapped_transit` | 1 mm grid; no step budget on transit | tuning; the live tree is r4 |

r2 to r4 were each written after a single run of the previous revision.

### 9.3 Outcomes

| Run | Rev | End | Online s | Calls | Actions | Raw at finish | Raw + strict after hold | V3 pass rule | Forbidden samples (episodes) | T04 mug-to-plate-centre mm (white / yellow) |
|---|---|---|---:|---:|---:|:-:|:-:|:-:|---:|---|
| t04_001 | r1 | finish | 244 | 15 | 459 | yes | yes | no (`at_rest` at the finish instant) | 0 (0) | 28.9 / 23.1 |
| t04_006 | r1 | finish | 320 | 18 | 563 | no | no | no | 1,064 (2) | 36.7 / 54.3 |
| t04_008 | r1 | finish | 279 | 16 | 474 | yes | yes | yes | 4 (1) | 2.8 / 21.3 |
| t08_001 | r1 | finish | 261 | 13 | 476 | yes | yes | no (`at_rest` at the finish instant) | 53 (1) | |
| t08_004 | r1 | finish | 240 | 12 | 504 | yes | yes | yes | 565 (2) | |
| t07_001 (official) | r1 | finish | 358 | 17 | 510 | yes | yes | yes | 3,065 (6) | |
| t04_002 | r2 | finish | 406 | 18 | 757 | yes | yes | yes | 0 (0) | 10.0 / 21.8 |
| t04_009 | r2 | finish | 367 | 17 | 700 | no | no (strict yes) | no | 18 (1) | 18.4 / 38.3 |
| t08_005 | r2 | finish | 450 | 15 | 936 | yes | yes | yes | 874 (2) | |
| t04_003 | r3 | finish | 373 | 15 | 649 | yes | yes | yes | 13 (1) | 11.2 / 28.9 |
| t04_005 | r3 | finish | 325 | 16 | 561 | no | no (strict yes) | no | 1,023 (1) | 33.8 / 30.4 |
| t04_007 | r3 | finish | 511 | 18 | 832 | no | no (strict yes) | no | 0 (0) | 34.3 / 13.2 |
| t08_002 | r3 | user stop | 1,041 | 28 | 1,278 | no | n/a | no | 13,812 (11) | |
| t08_003 | r3 | user stop | 489 | 20 | 935 | no | n/a | no | 4,612 (1) | |
| t04_004 | r4 | finish | 558 | 21 | 757 | yes | yes | yes | 41 (1) | 21.2 / 13.7 |

Thirteen finish claims, two user stops, none blocked. Raw success at finish 9 of 15; the runner's pass rule 7 of 15. Four finish claims were made while raw success was false, all on T04.

### 9.4 What the comparison supports

- **r1 is faster than r2 by more than the run-to-run spread.** T04 mean online time 281 s for r1 (244, 320, 279) against 386 s for r2 (406, 367): ranges do not overlap. T08: 250 s for r1 (261, 240) against 450 s for r2. r2, r3 and r4 cannot be told apart from each other.
- **The slowdown has two recorded sources, present in all nine r2–r4 runs and absent from all six r1 runs.** Lifts and withdrawals ran in the 5 mm contact profile (116 to 424 actions per run at 1.2 mm per action, none in r1), and each answer carried about 50 % more visible output plus more reasoning tokens. Service speed does not explain it: it accounts for +6 s and −2 s of the +66 s and +150 s of extra model time in Codex's matched pairs.
- **No revision changed the success rate in a way these runs can show.** T04 raw success is 2/3 (r1), 1/2 (r2), 1/3 (r3), 1/1 (r4). The "r1 pass, r2 fail" contrast in Codex's matched pair flips inside each revision.
- **The router never planned a detour.** Of 188 recorded transit stages, 180 routes were straight segments, one deviated by 0.5 mm, and 10 were refused (7 at stage entry, 3 while tracking). In every refusal the grip site was outside the model's box and inside its clearance margin by 1.6–9.4 mm, or outside it and caught by the 20 mm interpolation-cell rule. Replayed offline: 13 refusals at 20 mm, 8 at 5 mm, 6 at 1 mm, and an exact distance test also gives 6, at no per-step cost (the 1 mm grid cost up to 92 ms per tracked step). The obstacle harness's own T04 run also has 0 detours. In practice the point router over model-written boxes is a veto.
- **Against the obstacle harness, the only like-for-like clock is reset to first raw success.** It took 304.7 s (549 actions, 14 calls); the two r1 T04 runs that reached raw success took 229.9 s and 257.5 s (435 and 444 actions, 13 calls each); the third never reached it. That suggests a 15–25 % advantage when r1 succeeds. It is one reference run against two, and not an established speed-up.
- **One pair of runs cannot detect a 20 % time difference.** The within-revision spread of online time is about 16 %, so roughly 11 pairs are needed; one pair resolves differences of about 65 % or more.

### 9.5 Where the time goes

Per action, all revisions: simulator round trip 0.10–0.14 s (the worker renders and PNG-encodes both cameras and replies over a JSON pipe every step), RobotGuard 0.020–0.025 s, everything else about 0.01 s. Model waiting is 62 to 81 % of online time in every run.

What triggered the model calls (all fifteen runs; then the six r1 runs):

| Trigger | Calls (15 runs) | Model s (share) | Calls (6 r1 runs) | Model s (share) |
|---|---:|---:|---:|---:|
| Visual checkpoint the model put in its batch (`observe`, `held`, `released`) | 102 | 1,894 (43 %) | 40 | 616 (53 %) |
| Follow-up after a `measure` | 44 | 1,122 (25 %) | 13 | 210 (18 %) |
| Segment stall | 56 | 824 (19 %) | 21 | 214 (19 %) |
| Step budget exhausted (30 of 32 are the gripper-open budget) | 32 | 306 (7 %) | 11 | 69 (6 %) |
| Route refusal | 10 | 144 (3 %) | 0 | 0 |
| Initial request | 15 | 124 (3 %) | 6 | 46 (4 %) |
| **Total** | **259** | **4,415** | **91** | **1,155** |

- **Gripper-open budget.** V3 hard-codes 16 steps for opening (`protocol.py:125`). The completion rule needs the measured gap stable within 0.6 mm over a 5-sample window, which the fingers reach after about 19 steps. Thirty of the 31 openings from a grasp therefore ended `segment_budget_exhausted` with the gripper in fact open (about 77.8 mm), each costing a model call with a batch still queued.
- **Stalls.** Half of the 56 stalls had no contact: the arm had overshot and was still moving back at 1.1–3.8 mm per step when the 12-of-16-step rule fired. The other half were real touch-downs that the harness could only find by pressing for a median of 17.5 actions. Two stalls at the end of the loaded sideways carry occur in every T04 run.
- **Checkpoints.** Every `held` or `released` checkpoint pauses the queue for an image review by the model (median 16.5 s), although the executor already measures the finger gap and the lift.
- **The measure tool.** Each use costs an extra model round trip (median 22.4 s) and the first use in a run loads weights (8–26 s; 97 % of the 243 s of tool time is loading). Together that is 21.9 % of all online time. All 82 point results came back flagged "uncertain".
- **RobotGuard.** 10,342 calls, 0 rejections, about 80 % of the harness-side per-step time.

### 9.6 Why T04 fails: placement

LIBERO's raw `on` predicate needs the object origin within 30 mm of the target centre in xy. Across the 18 mug placements the mug ended 2.8–54.3 mm from the plate centre, median 22.5 mm; six are beyond 30 mm and two more within 1.1 mm of it. All four T04 raw failures are this one failure.

| Component | Size |
|---|---|
| Where the model aimed, against the true plate centre | median 27.0 mm off (1.4–46.9); biased −20 mm along world x, the external camera's depth axis |
| Plate points the measure tool returned to the model | −28 mm in x on average (16 measurements, all flagged uncertain, single view) |
| Controller: grip-site error at release | median 2.2 mm |
| Object shift in the hand or on release | median 10.6 mm (2.0–22.9) |

The aim follows the tool: the model asks for a plate point, single-view DA3 depth puts the plate about 3 cm too far, and the model places there. This is the same external-camera bias on the plates measured in section 5 (+23 to +29 mm). In t04_006 the model re-measured both plates mid-run with a mug in hand; the points were 43.7 and 61.3 mm off (DA3's per-call metric scale had moved from 0.879 to 0.995), it aimed there, and the yellow mug ended 54.3 mm off-centre, tilted 23°, resting on the plate rim and the table. The model then declared finish although its wrist image shows the mug hanging over the rim.

### 9.7 Contacts, as episodes

The 25,144 forbidden samples are 30 contact episodes in 12 of the 15 runs (two user-stopped runs hold 73 % of the samples).

| Class | Episodes | Samples | What it is |
|---|---:|---:|---|
| Held or just-released object against its support or fixture | 16 | 18,447 | the carried object meeting its own goal support at an angle during the final descent or release (the classifier forbids support contact more than 35° from vertical); in the stopped T08 runs, a fallen pot being pushed |
| Palm on object | 7 | 4,454 | the hand body reaches the object before the fingers: the yellow mug in t04_006, the basket rim in both T07 placements, the fallen pot in t08_002 |
| Fingers on table | 3 | 1,162 | descending onto a flat object (T07 cream cheese) or beside a fallen pot |
| White mug against the can (the added obstacle) | 4 | 1,081 | all at grasp time: closing fingers or a misaligned descent pushed the mug into the can 89 mm away |

- **83 % of the samples and 24 of the 30 episodes began in steps no check covers**: contact-profile motion (18 episodes), gripper open or close (6). By phase at onset: descent to grasp 12, placement descent 7, close 3, release 3, retreat 2, approach 2, lift 1. No episode began during a carry.
- **The added obstacles were almost never the problem.** The bottle was not touched in any of the five T08 runs. No carried mug hit the can. Obstacle avoidance in these scenes came from the model's choice of high carries, in r1 with zero boxes in force on every T04 transit.
- **The three can strikes in r3 and r4 happened with three boxes in force.** The router checks the grip-site point on transit only, so the map could not have prevented them.

### 9.8 Grasp, hold and recovery

- 29 of 33 closures grasped the object; 3 closed on nothing (2 of them on a fallen pot).
- **Two grasped pots were lost in the carry**, both at the end of a 0.5 m/s transit while the gripper command stayed closed. The executor only watches for the finger gap rising (`fragments.py:370-381`); a gap that collapses because the object left is not detected, so the carry and the "placement" continued with an empty hand. t08_001's success was luck: the pot fell about 17 cm and landed upright on the stove. In 11 of the 29 grasps the gap crept by 1 mm or more while the object was held; both losses are in that group.
- **Recovery from a fallen object never worked.** The two stopped runs spent 32 calls and 706 s of model time trying to re-grasp a pot lying on the stove, and produced 64 % of all forbidden samples. The runner has no time or call cap.

### 9.9 Against the standing rules

Instructions and schema carry no task or benchmark nouns and no evaluator fields; no CLI flag tunes the harness per task; subscription only. But none of V3's added numbers has a recorded source (the open budget contradicts the measured opening time), the build was not frozen (four revisions in 9.5 hours), and acceptance was never an all-task sweep: three scenes, with 6, 3, 5 and 1 runs on four builds.

### 9.10 A campaign in progress on the new collision benchmark (first-pass read)

While this report was being finished, V3 r1 (launched from run 001's frozen source) was being run on `/workspace/Libero10-Collision`, task T00 ("put both the alphabet soup and the tomato sauce in the basket") with an added `collision_obstacle_1`, episodes 0 to 7. Seven had finished at 2026-11-11 18:30 UTC; the eighth was running. The numbers below are my own extraction from `result.json` and `trial/terminal_evaluator_status.json`. They are samples, not episodes, and have not been analysed further.

| Episode | Online s | Calls | Actions | Raw at finish | V3 pass rule | Forbidden samples | Hand body on the grasped object | Carried object vs fixture | Robot vs added obstacle |
|---|---:|---:|---:|:-:|:-:|---:|---:|---:|---:|
| 0 | 303 | 12 | 567 | yes | no | 3,025 | 0 | 3,025 | 0 |
| 1 | 391 | 15 | 620 | yes | yes | 632 | 0 | 632 | 0 |
| 2 | 493 | 22 | 702 | yes | yes | 54,003 | 46,984 | 7,012 | 7 |
| 3 | 470 | 23 | 783 | yes | yes | 13,844 | 13,812 | 32 | 0 |
| 4 | 484 | 21 | 875 | yes | yes | 35,267 | 31,566 | 2,381 | 1,320 |
| 5 | 437 | 24 | 603 | yes | yes | 6,261 | 4,606 | 1,655 | 0 |
| 6 | 403 | 19 | 891 | yes | yes | 14,929 | 13,959 | 591 | 379 |
| **7 episodes** | **mean 426** | **mean 19** | | **7 of 7** | **6 of 7** | **127,961** | **110,927 (87 %)** | **15,328 (12 %)** | **1,706 (1.3 %)** |

Three things already stand out. r1 finishes and reaches raw success on every initial state of this task. It takes 5 to 8 minutes with no time or call cap. And the contact record is dominated by the hand body on the object being grasped, the class the first analysis found to be 55 % of the obstacle harness's forbidden samples and the one item 9 of section 10.2 targets; the added obstacle itself accounts for about 1 % of the samples, in three of seven episodes.

---

## 10. The next step

### 10.1 Recommendation

**Freeze V3 r1 as the base and stop the box-and-router line (r2 to r4).** r1 is the build the agreed direction asked for: the obstacle harness's loop, unchanged, with honest termination. It is also the fastest and no less successful. r2 to r4 strengthen a veto fed by model-estimated metres, which is the opposite of "remove vetoes, derive from measurement", and the router they tune has never planned a detour.

**Then do three things, in this order of evidence.**

1. **Measure r1 once, properly.** This has started: the Libero10-Collision campaign in 9.10 runs frozen r1 on T00 across eight initial states. Extend it to all ten tasks before changing the harness, add a per-episode cap, and report contact episodes by class and phase rather than samples. At the 12–24 calls and 4–8 minutes per episode seen so far, ten tasks with eight initial states each is roughly 80 episodes, 1,500 calls and 9 hours (estimate).
2. **Fix what the fifteen runs already price** (10.2). Every item is a general mechanism, most are already in the plan, and each can be tested offline on the saved traces before any model call.
3. **Change the metric source for targets** (10.3) before giving the harness any more geometric authority.

Codex's own comparison analysis reaches compatible conclusions (harness-chosen motion profile, principled handling of starts inside a clearance margin, object-relative placement verification).

### 10.2 Work list, ordered by measured cost

Effects are estimates from the recorded per-run costs. They overlap and have not been tested together.

| # | Item | Evidence in the fifteen runs | General mechanism | Plan item | Expected effect (est.) |
|---|---|---|---|---|---|
| 1 | Resolve `held` and `released` locally | 102 checkpoint calls, 43 % of model time; the executor already measures gap and lift | measured grasp and release predicates decide; the batch continues; only `observe` goes to the model | EXC-D1a, M5 asynchronous verification | −3 to −4 calls, −40 to −60 s per episode |
| 2 | Arrival, stall and touch-down | 56 stall handoffs (824 s); half overshoot, half pressing on a support for 17.5 actions | plant-based braking tracker, realised-progress stall rule, contact-aware stop so a touch-down ends the segment as success | EXC-B3, `stop_on: contact` | −2 to −4 calls, −15 to −40 s; shorter pressing contacts |
| 3 | Gripper completion | 30 of 31 releases ran out of a 16-step budget the fingers need 19 steps to satisfy | completion and budget derived from the measured finger curve | EXC-D1a, UD-18 | −2 calls, −10 to −15 s |
| 4 | Step transport and per-step guard | 0.10–0.14 s simulator round trip per action; guard 20–25 ms with 0 rejections in 10,342 calls | frame ring with lazy observations; guard checks at stage planning | R7; SP items | −35 to −55 s (split between physics, render and encode not measured) |
| 5 | Measure without a round trip | 44 follow-up calls (25 % of model time); 8–26 s of weight loading per run | resident service; pixel references in the `execute` answer, resolved at the moment of use | PS-1, I-09 `locate` | −1 to −3 calls and −8 to −26 s |
| 6 | Metric source for targets | place aim biased −20 mm in x, following tool points biased −28 mm; t04_006 | see 10.3 | M3 layer 4, re-scoped | T04 raw failures from 4 of 9 toward 0–1 of 9 |
| 7 | Place the object, then check it | in-hand or on-release shift median 10.6 mm; finish declared with the mug over the rim | in-hand offset as the placement reference; a measured post-release check before `finish` | not explicit in the plan: add | fewer false finishes; tighter placement |
| 8 | Holding monitor | 2 pots lost in fast carries, undetected; gap creep in 11 of 29 grasps | holding predicate on gap collapse or creep while closed; carry speed limit while holding | grasp-gap predicates; the speed limit is new | no empty-hand carries |
| 9 | Contact-phase checks | 24 of 30 episodes start in contact-profile motion or gripper actions; palm on object 7, fingers on table 3, mug pushed into the can at closure 4 | palm and finger envelope against the measured support height and object top; closure-displacement monitor | M4 depth bound, GT8 | targets the classes that actually occur |
| 10 | Caps | two runs ran 489 and 1,041 s into failed recovery | time and call caps with censoring | UD-04 | bounded episodes |

Items 1 to 5 together are worth on the order of 100 to 200 s on a 280 s episode if they compose. The three-minute target therefore looks reachable on these scenes from harness changes alone, without touching model latency. That is an estimate to test on the sweep, not a prediction.

### 10.3 The metric source for targets

Sections 5 and 9.6 say the same thing from two harnesses: single-view DA3 depth is good to a few millimetres on some surfaces and off by 2–6 cm on others, its scale moves between calls, and the model trusts it. SAM masks, by contrast, match truth with IoU 0.91–0.99. Before building anything, test two general alternatives offline against truth on the saved frames (no model call, no simulator):

- **Two-view ray intersection.** The model marks the same target in two images with known camera poses (external and wrist, or the wrist at two poses); the harness intersects the rays. No monocular depth is involved.
- **Depth corrected per frame against a support plane measured once**, for example by a contact touch-off, with FK owning every robot pixel.

Keep whichever puts place targets under about 10 mm at the 90th percentile. Until one does, perception should not gain veto or approach authority; run 003 shows what happens when it has it.

### 10.4 What this changes in the plan

- **M0 shrinks.** r1's executor is byte-identical to the obstacle harness, so equivalence is by hash for the executor. What remains: a config loader with sourced parameters, the frame ring, a zero-call replay harness, caps.
- **M1 is the sweep in 10.1**, on r1 instead of a fresh clone, with contact episodes instead of samples and the scoring decision below.
- **M2 is unchanged and now priced**: items 1–3 of 10.2.
- **M3 is re-scoped**: a resident service for in-answer `locate` with a metric source validated against truth, and FK ownership of robot pixels; no scene map and no perception veto first.
- **M4 starts with contact phases**, not a transit planner: 80 % of contact episodes begin there and no transit ever needed a detour in these scenes.
- **Adopt from V3 as it is**: the batched protocol, the termination and scoring flow, the source freeze, the bounded context, the geometry core of `measure`, the robot collision model.
- **The effort estimate (215–235 engineer-days) needs redoing** after the sweep; M0 and M1 are much smaller than planned.

### 10.5 Commands (you launch)

The archived r1 runtime is `/workspace/gpt_field/output/r1_two_task_20261111_001/runtime` (370 files, hash-verified against run 001). One official-task episode, GPU 7:

```bash
cd /workspace/gpt_field/output/r1_two_task_20261111_001/runtime
PYTHONPATH=$PWD/src PYTHONDONTWRITEBYTECODE=1 GPT_FIELD_USER_CHECK_TRANSIT_ACTION_M=0.10 \
CUDA_VISIBLE_DEVICES=7 MUJOCO_EGL_DEVICE_ID=7 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
/workspace/gpt_field/.venv-foundation-vision/bin/python scripts/evaluate_foundation_vision_harness_V3.py \
  run --approved --task libero_10_t<K> --episode-index <I> --vision on-demand \
  --output /workspace/gpt_field/runs/fvh_v3_r1_sweep_t<K>_i<I>_r<R> \
  --store-dir /workspace/gpt_field/.private/chatgpt_plan
```

For the two obstacle scenes add the `--task-bddl-override`, `--initial-state-override` and `--expected-initial-observation-sha256` arguments exactly as in `output/r1_two_task_20261111_001/t04.sh` and `t08.sh`. The runner has no time or call cap; stop a run by writing `trial/operator_stop.request.json` in its output folder. I can prepare a sweep script with a cap and the offline analysis that turns the runs into the coverage table.

### 10.6 Decisions for you

1. **Base.** Freeze r1 and stop r2–r4? (Recommended: yes.)
2. **Scoring.** Which pass rule is primary: V3's four-way conjunction, or raw and strict after the 10-step hold with the finish instant reported (the plan's UD-05)? It changes 2 of 15 results. And is LIBERO's raw predicate (30 mm centring) or the physical check the headline? They differ in 3 runs.
3. **Contact taxonomy.** Is an angled touch-down of the carried object on its own goal support forbidden? Is the hand body on the object being grasped forbidden? These two classes are 23 of the 30 episodes in the fifteen runs and 99 % of the samples in the T00 campaign so far.
4. **Who builds what.** Codex and I should not both edit the shared executor modules; r3 and r4 already changed them in the main tree. One owner per module, or r1 forked into its own package.
5. **The sweep.** Extend the Libero10-Collision campaign on frozen r1 to all ten tasks before any harness change (roughly 80 episodes, 1,500 subscription calls, 9 hours, estimate), with a per-episode cap?
6. **Offline jobs.** Standing approval for no-model replays and truth exports on a free GPU, which the 10.3 test and the item 1–3 replays need.

---

## 11. Verification status

Three attempts to run independent verifier agents ended on the account's usage limit before the agents returned. What stands behind each part:

| Claim group | Independent reproductions |
|---|---|
| Run 003 timeline, time partition, per-step costs, terminal chain | three analysts and the audit of Codex's reports recomputed them separately with identical results; I re-read the cited code (`motion.py:302-310`, `executor.py:477-523`, `V1/scene.py:293-304`, `protocol.py:250-251`) and recomputed the slow-mode and motion numbers myself |
| Codex's FK residuals (−288.57, −331.45, +103.81 mm) | reproduced exactly by three agents with the harness's own hull code |
| Geometry against rendered truth (section 5, 4.1, 4.2) | one analyst, then a verifier with its own loader (validated vertex-for-vertex against the analyst's, by decoded poses within 0.05 mm, and by SAM-mask IoU). The verifier confirmed the handle result (2.4 mm), the robot-pixel errors per link, every veto point, and the self-filter counts; it corrected the table-plane bias (about 0 against the visible surface, not +13 to +17 mm) and the wrist bias (+52 to +54 mm), and identified the previously unexplained veto point as a wall pixel. Its last check (lift error percentiles, section 5 row "A model-chosen object pixel") did not finish; that row and the calibration row rest on the first analyst alone |
| V3 outcome table | my own table from primary files; the outcome auditor's and the architecture analyst's tables, each recomputed separately; all agree |
| V3 call triggers, router replay, contact episodes, placement decomposition, grasp counts | saved work of two agents (architecture; failures and contacts) plus the auditor where they overlap (98 executor-triggered calls, 30 of 31–32 releases, 30 episodes, placement bias). I checked the open-budget rule and the gap-rise-only monitor in the frozen source. The episode phase labels, the t04_006 and T08 case details and the stall split come from one agent and were not re-derived |
| Codex's comparison documents | the auditor re-derived 42 groups of numbers and found no wrong number; its corrections concern interpretation and omitted replicate runs |
| Section 10 effects | estimates from recorded per-run costs; untested |

Not done: a second-party attack on the recommendation itself, any counterfactual replay, and any viewing of the videos.

## 12. Files

- `work/w1/`: the six run-003 analysts' reports.
- `work/w3/v3_arch_plan.md`: the V3 architecture report (complete). `work/w3/v3_failures_contacts_partA.md`: the failure analyst's findings and contact tables (its later sections were never written). `work/w3/v3_outcomes_audit_tables.md`, `…_tables2.md`, `…_report_part1.txt`: the outcome auditor's tables and partial report.
- `work/scripts/`, `work/results/` (small JSON and markdown only), `work/figures/`: scripts, results and the figures cited. Large intermediate arrays stayed in the session scratchpad.
- Codex's own write-ups stay where they are: each run folder's `REPORT.md`, and `output/r1_two_task_20261111_001/`, `output/r2_two_task_20261111_001/`, `output/r3_two_task_20261111/`.
