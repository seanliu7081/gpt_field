# timeline_speed — where the 208 s went and how fast the robot moved (V2 run 003, T04 can obstacle)

Analyst: timeline_speed. Sources: `trial/trace.jsonl` (61 action rows + reset + policy_terminal), `trial/foundation_vision_harness_V2/events.jsonl` (112 events), `vision/snapshots.jsonl` (18 jobs) + `vision/*.npz`, `trial/requests/*.{result,response,stream}.json`, `result.json`, `source_at_launch/src/gpt_field/...`. All numbers below are produced by the three scripts listed in section 5; row numbers are `trace.jsonl` action steps (row k = k-th dispatched action; decision-time events in `events.jsonl` carry `step = k-1`, feedback events carry `step = k`). "online s" = `online_wall_s` of the runner clock; event/snapshot monotonic times were mapped onto it with T0 = 1928163.7110 (see section 4, uncertainty ±0.03 s). Online-time zero = runner `control_started`; the trace's `online_wall_s` for a row is taken at the end of that row (runner.py:93-98, 230-238).

## 1. Five-line summary

1. The 208.39 s online wall splits additively (recomputed from trace rows, matches result.json): model requests 106.66 s (51.2 %), main-thread waits for perception 57.09 s (27.4 %), command filter 29.18 s (14.0 %), simulator stepping 9.59 s (4.6 %), feedback/recording/status/trace/other 5.87 s (2.8 %). Only ~31 s (15 %) was spent actually dispatching the 51 fragment commands' filter+sim work on the 48 pure control steps.
2. Of the 57.09 s of perception waits, 23.34 s were the five source-binding waits (all `waited=true`), of which 14.45 s (steps 6, 48, 61) blocked a `move_relative` candidate that never reads the binding (executor.py:56-58, 454-455 vs 410-443) — Codex's claim is confirmed from code; the remaining 33.8 s were seven forced `_recover` refreshes, and about 13.3 s of those re-processed byte-identical frames (jobs 11/12 = job 10, jobs 15/16 = job 14; SAM+DA3 cache hits, identical `scene_points`/`unresolved_points` hashes).
3. The robot moved 48.6 mm net in 208 s. The one completed segment (rows 7-45, nominal -Y 50 mm) covered a 47.37 mm path in 39 steps = 1.21 mm/step; 1.60 mm/s over the 29.2 s of rows 8-45, 1.19 mm/s including row 7's 10.2 s of waits. The fragment tracker requested the full remaining distance every step (50.0, 49.5, 48.4 ... mm), the filter capped every one of the first 37 steps to 5.00 mm because scene age > 5 s, and the OSC realised 25.2 % of the 5 mm per 50 ms step (1.26 mm). The last 8 fragment steps (rows 52-59, 5.7 s) were rotation-only commands with ≤0.13 mm translation each.
4. Slow mode was structurally always on: scene age at all 51 dispatched commands was 5.40-19.81 s (median 12.38); 62 of 63 filter calls saw age > 5 s. A full perception job takes 4.47-5.26 s of worker processing plus ~0.43 s of npz saving before it is published (minimum publish latency 4.90 s for a full job), so a <5 s scene exists only within ~0.1 s of publication. Cached same-frame re-jobs still cost 3.16-3.33 s + 0.43 s because the untimed assembly/`_prepare`/save pipeline (~3.0-4.3 s/job) dominates over SAM+DA3+geometry (1.45-3.27 s/job).
5. The six GPT-6 Astra requests (26.53, 14.62 repair, 8.73, 16.45, 14.77, 25.57 s) are within -3.5/+3.0 s of the H1 latency fit (0.050-0.061 s per reasoning token observed vs 0.051 in the fit): a normal service window. The protocol-repair request cost 14.84 s (7.1 %). At step 59 the harness handed off to the model 4.55 s before frame 59's job finished (published ≈182.5 s); request #6 then aged the next source frame to 30.6 s, which the binding at step 61 turned into the terminal `scene_expired`.

## 2. Findings (each with evidence and confidence)

### F1 — Additive partition of the 208.39 s (confidence: high)
Recomputed from `trace.jsonl` per-row fields (`decision_latency_s`, `simulator_step_wall_s`, `feedback_wall_s`, `recording_submit_wall_s`; 61 action rows + the `policy_terminal` row's 4.84 s decision) and `result.json` `performance.timings` for `status_write`/`trace_write`:

| component | s | % of online | source |
|---|---:|---:|---|
| decision total (62 decisions) | 193.136 | 92.7 | Σ trace `decision_latency_s` |
| &nbsp;&nbsp;model requests (6) | 106.662 | 51.2 | Σ trace `decision.api_latency_s` = result `agent_stats.timing.model_s` |
| &nbsp;&nbsp;perception waits (`_wait`, executor.py:230-238) | 57.090 | 27.4 | result `agent_stats.timing.perception_wait_s`; trace residual decision−model−filter = 57.294 |
| &nbsp;&nbsp;command filter (63 calls) | 29.180 | 14.0 | Σ trace `control_timing.filter_wall_s` (+0.0115 terminal row) = result `command_filter_s` |
| &nbsp;&nbsp;other decision overhead | 0.204 | 0.1 | 57.294 − 57.090 |
| simulator step (61) | 9.587 | 4.6 | Σ trace `simulator_step_wall_s` |
| feedback (`observe_transition`) | 1.790 | 0.9 | Σ trace `feedback_wall_s` (max 0.380 s at row 33) |
| recording submit (123 calls) | 1.627 | 0.8 | Σ trace `recording_submit_wall_s` |
| status_write (62) / trace_write (63) | 1.191 / 0.283 | 0.7 | result.json `performance.timings` |
| unaccounted | 0.773 | 0.4 | 208.387 − 207.614 |
| **total** | **208.387** | 100 | result `online_wall_s` 208.3873 |

Codex's partition (106.66 / 57.09 / 29.18 / 9.59 / 5.87) is CONFIRMED to the last digit; "other 5.87" = 1.790+1.627+1.191+0.283+0.204+0.773.

### F2 — The 57.09 s of perception waits sit in 7 rows; binding waits 23.3 s, forced refreshes 33.8 s (confidence: high for row totals, medium ±0.5 s for per-episode splits)
Per-row wait = `decision_latency_s − api_latency_s − filter_wall_s` (exact): row 2: 3.91 s; row 5: 10.22; row 7: 10.24; row 47: 12.03; row 49: 4.77; row 50: 11.16; row 62 (terminal decision): 4.83 → 57.17 s (the other 55 rows contribute 0.13 s of overhead). Episode splits from event intervals (`segment_started → source_binding` for bindings; previous event → `local_reobserve` for refreshes, each refresh interval including one rejected filter call of ≈0.3-0.5 s):

| row (event step) | episode | wait (s) | job waited for | evidence that the executed candidate needed it |
|---|---|---:|---|---|
| 2 (1) | binding | 3.90 | job 2 (frame 0, targets of plan #1) | needed: segment_01 had `grounding` → `ground_candidate(... self.source_scene ...)` executor.py:424-427 |
| 5 (4) | binding | 5.00 | job 3 (frame 3) | formally used (absolute `move_to_pose`, executor.py:438-442) but delta = 0: resolved xyz [-0.1,-0.11,0.65] == model xyz (events `candidate_selected` step 4) |
| 5 (4) | forced refresh | ≈5.2 (interval 5.63) | job 4 | `_recover` executor.py:493-498 after `local_observation_needed` |
| 7 (6) | binding | 4.85 | job 5 (frame 5) | **not used**: candidate `move_relative` → executor.py:412-416 sets xyz from `entry_state`; line 438 tests the *original* skill (`move_relative` ≠ `move_to_pose`) so `source_anchors` is never read; `grounding` is None so 424-435 skipped |
| 7 (6) | forced refresh | ≈5.4 (interval 5.40) | job 6 | the bound job-5 scene was already 21.52 s old at `candidate_selected` → `scene_expired` (motion.py:302-304) |
| 47 (46) | forced refresh ×2 | ≈9.0 + ≈3.2 (intervals 9.47, 3.64) | jobs 11, 12 (frame 46) | both byte-identical to cadence job 10 (see F3) |
| 49 (48) | binding | 4.77 | job 13 (frame 47) | **not used** (`move_relative`, same code path) |
| 50 (49) | forced refresh ×3 | ≈4.5 + ≈3.15 + ≈3.2 (intervals 4.91, 3.59, 3.62) | jobs 14, 15, 16 (frame 49) | first after `scene_expired` on job 13 (age 20.4 s); jobs 15, 16 byte-identical to job 14 |
| 62 (61) | binding | 4.83 | job 18 (frame 60) | **not used** (`move_relative`; the later segment_02 carried the grounding) and the bound scene was 30.60 s old on arrival |

Totals: binding 23.34 s (5 of 5 `source_binding` events have `waited: true`); structurally unnecessary bindings (steps 6, 48, 61) 14.45 s = 25 % of the perception wait, 6.9 % of the run — CONFIRMS Codex (4.848 / 4.772 / 4.825 s). Note the binding mechanism also *replaced* the navigation scene (`self.scene = snapshot`, executor.py:270-271) with a snapshot that was older than 20 s at steps 6 and 61 and 19.8 s at step 48 (expired one step later, row 50), because binding jobs are submitted only after the model answers (executor.py:376-379) on the observation captured before the request (scene.py V1 `submit` lines 32-39 reuse the earlier capture stamp of the same observation object). Age at first use after each binding = request latency + binding wait: 13.95 s (step 4: 8.73+5.00), 21.52 s (step 6: 16.45+4.85), 19.79 s (step 48: 14.77+4.77), 30.60 s (step 61: 25.57+4.83).

### F3 — ~13.3 s of waiting re-processed byte-identical frames; the worker's untimed pipeline, not SAM/DA3, dominates (confidence: high for identity and durations; medium for the 13.3 s attribution)
`vision/*.npz` hashes: jobs 10, 11, 12 (frame 46) have identical `scene_points` (28301×3, sha256 prefix 57c644d3328e) and `unresolved_points` (5089×3, e643dc9529e5); jobs 14, 15, 16 (frame 49) likewise (24159×3 dcd5db186e77; 7903×3 86eca7148b9e); their `snapshots.jsonl` `inference_cache` shows `depth_hit: true, segmentation_hit: true` and `timings_s` ≈ 10 µs. Cause: `_recover` (executor.py:493-515) calls `_refresh(force=True, wait=True)` on the *same observation object*; `_FramePerception.process` keys its cache on `(frame_id, captured_at_s)` (scene.py V2:69-73) so SAM and DA3 are skipped, but `_assemble`/`_prepare`/`_save` run again (3.16-3.33 s + 0.43 s). Job 11 additionally queued ~5.7 s behind the in-flight cadence job 10 on the same frame (job 10 published at ≈129.19 s; the main thread waited until 132.95 s for job 11). Waste ≈ 3.75 (job 11 beyond job 10) + 3.2 (job 12) + 3.15 + 3.2 (jobs 15, 16) ≈ 13.3 s with zero evidence change.

Worker cost structure (processing = `generated_at_s − max(submit, previous publish)`; save = gap between `generated_at_s` and the consumer's `source_binding`/`local_reobserve` event, n=12, median 0.427 s, range 0.415-0.450):

| job class | n | processing excl. save (s) | timed SAM+DA3+geometry (s) | untimed remainder (s) |
|---|---:|---|---|---|
| full job, main thread blocked waiting (jobs 3,4,5,6,10,13,14,17,18) | 9 | 4.47-5.26 (mean 4.79) | 1.45-2.23 | 2.7-3.5 |
| full cadence job during active control (jobs 7,8,9) | 3 | 6.82-7.35 (mean 7.13) | 2.77-3.27 | 4.05-4.31 |
| cached same-frame re-job (11,12,15,16) | 4 | 3.16-3.33 (mean 3.22) | ≈0 | 3.16-3.33 |
| job 1 (cold start, no targets) / job 2 (depth cached, 6 new targets) | 1/1 | 7.37 / 3.68 | 2.34 / 0.71 | 5.02 / 2.97 |

Sums: `worker_s` 94.77 s; SAM 19.08 + DA3 4.11 + geometry 4.50 = 27.70 s; 67.08 s outside the subtimers (CONFIRMS Codex), of which ≈7.7 s is `_save` (18 × 0.43) and the rest `_assemble`/`_prepare` (FK ray evidence, voxel grouping, memory merge; scene.py V2:331-501). The 0.43 s save is on the critical path of every waited job (12 waits ≈ 5.1 s of main-thread waiting on `np.savez_compressed`, scene.py V1 `_loop`: process → `_prepare` → `_save` → publish).

### F4 — Slow mode (5 mm cap) was active at every dispatched command and is structurally unavoidable with this pipeline (confidence: high)
`motion.py:308-310`: when `age > stale_slow_s (5 s)` the command is limited to `unknown_command_m / length` = 0.005 m. Trace `motion_evidence.scene_age_s` at the 51 accepted calls: min 5.398 s (row 7, first command after job 6 published), median 12.382, max 19.806 — 51/51 above 5 s; `response_model_slowdown` was false at all 51. Reconstructed ages of the 12 rejected calls: 13.95, 5.22 (step 4), 9.44, 13.09 (step 46), 4.88, 8.46, 12.08, 12.51 (step 49), 20.05 (step 59, logged), 30.61 (step 61, logged): 62 of 63 calls > 5 s; the single 4.88 s call (first call after job 14) was rejected on geometry (`local_observation_needed`), so no command ever ran unscaled by age. Structural argument from the data: publish latency = processing (≥4.47 s for any full job) + save (0.43) ≥ 4.90 s (job 14), so a scene can be younger than 5 s only during the first ~0.1 s after publication; during execution the cadence refresh (refresh_steps = 10, V1 SceneConfig) produced a new frame every 10 steps ≈ 7-8 s while each job took 7.1 s + 0.43 s under contention, so the scene in use was 5.4-19.8 s old. Scale equalled the pure age limit (0.005/|candidate|) at 47 of 51 steps; at rows 46, 49, 50, 51 it was halved/quartered further because the 5 mm option was rejected (`external_or_robot_constraint` at 46, 49; `unresolved_swept_region` at 50, 51); at rows 52-59 the filter accepted `rotation_first` (translation zeroed) after both scaled translations hit `unresolved_swept_region`.

### F5 — Motion: 1.26 mm per step, 1.2-1.6 mm/s; 8 of the last 9 fragment steps produced no translation (confidence: high)
Completed segment rows 7-45 (events `segment_result` at step 45, `fragment_complete`, 39 executed steps, final position error 2.69 mm): path 47.37 mm, net 47.36 mm (start [-0.0527,-0.0113,0.6869] → end [-0.0532,-0.0586,0.6867]); 1.215 mm/step; elapsed 39.92 s from end of row 6 to end of row 45 (→ 1.19 mm/s) of which row 7 alone took 10.70 s (binding 4.85 + refresh 5.4 + filter 0.26 + sim 0.15); rows 8-45: 29.22 s for 46.85 mm → 1.60 mm/s; inside the segment: filter 19.31 s, sim 6.24 s, waits 10.29 s, model 0. The tracker's candidate equalled the remaining goal distance at every step (trace `progress.goal_distance_before_m` = |candidate|×0.1 m: 50.0, 49.5, 48.4, 47.3, 46.0, 44.8 mm ...; capped at 100 mm by the transit profile), the filter accepted 5.00 mm at rows 7-43 (37 steps, `scale` = 0.100 → 0.863), 4.55 mm nominal at row 44 and a 0 mm orientation-only command at row 45. Σ requested 1054.2 mm, Σ commanded 189.5 mm, Σ actual 47.37 mm; per-step OSC realisation actual/commanded = 0.252 median (p10-p90 0.211-0.253 over all fragment steps). Counterfactual arithmetic only (not a prediction; OSC saturation and the shrinking candidate are ignored): median candidate 27.1 mm × 0.252 = 6.8 mm/step vs 1.26 mm/step observed.
Whole run: net end-effector displacement 48.57 mm (row 1 before-state → row 61 after-state), total path 49.22 mm; 17 of 61 steps moved < 0.2 mm: the 9 near-stationary holds (rows 1-6, 48, 60, 61) and the 8 fragment rows 52-59. Rows 52-59 (171.82-177.52 s, 5.70 s): variant `rotation_first`, accepted translation 0.00 mm, accepted rotation 0.15-0.16 mrad (candidate rotation 1.3-1.4 mrad × limit 0.116), actual translation 0.131, 0.030, 0.004, then ≤0.001 mm, actual rotation ≤0.14 mrad, while the fragment kept requesting 43.2 mm; `rejected_options` = `scaled:unresolved_swept_region` ×2 each step; `unknown_nearby_points` 1226 at row 52 then 0 (no body motion → nothing checked). The stall ended only because job 16's age reached 20.05 s at row 60 (`scene_expired` → handoff, events step 59).
Dependency: commanded-mm figures use TRANSLATION_SCALE_M = 0.1 m per unit action (`action.py:20-23`; `agent_speedup_v2_user_check_sim.py:65-79` patches the live OSC `output_max[:3]` to it after reset; `configuration.json` `osc_translation_scale_m: 0.1`; `simulator.json` `metadata.user_check_osc_translation_scale_m: 0.1`). The brief's "0.05 m per unit" is the stock controller block captured in `simulator.json` *before* reset (runner.py:139 writes it, :140 resets). If the live scale had been 0.05, commanded values halve (2.5 mm) and the realisation doubles (0.50); actual mm are unaffected.

### F6 — Per-step cost on the 48 pure control steps: 0.77 s/step, two thirds of it the filter; contention with the perception worker adds ~0.26 s/step (confidence: high for costs, medium for the contention attribution)
48 fragment rows with no model call and no wait (`wait_plus_overhead_s` < 0.2): step period mean 0.765 s (p50 0.693, p95 1.354, max 2.145 at row 33); `decision_latency` mean 0.506 (p50 0.457) of which filter 0.505 (decision − filter mean 1.5 ms); simulator step 0.158 (p50 0.151, max 0.259); feedback 0.032 (p50 0.021, max 0.380 at row 33); recording 0.028 (p50 0.021, max 0.188 at row 51); status_write 0.019 mean / 0.516 max and trace_write 0.0045 (result.json); other 0.041 (p50 0.021; spikes 0.53 s at row 13, 0.41 s at row 26). Non-simulator overhead ≈ 0.61 s/step mean (0.54 p50): 1.5-2.2× the brief's H1 figure of 0.28-0.40 s/step and ≈12× the uc7.2 target of 0.05 s/step. Filter by outcome (result.json `motion.timing.latency`): accepted 51 calls 25.58 s (mean 0.502, p50 0.454, p95 1.060, max 1.574); rejected 12 calls 3.60 s (mean 0.300; the 4 `scene_expired` calls cost 0.003-0.012 s, logged 0.0029 at step 59 and 0.0115 at step 61). Contention: restricting to rows 8-45 (one assessed option each), the filter took 0.319 s mean (p50 0.289, max 0.539; rows 8-16, 35, 36) when no perception job was processing versus 0.576 s mean (p50 0.454, p90 1.035, max 1.574) while a job was processing (27 rows); step period 0.582 vs 0.845 s; simulator step unchanged (0.153 vs 0.163). Conversely the three cadence jobs processed during control took 6.8-7.3 s versus 4.5-5.3 s when the main thread was blocked (F3). Both directions are consistent with a shared-GIL/CPU effect in one process (scene.py V1 `SceneService` runs the worker as a `Thread`), inferred from timing coincidence only.

### F7 — Model requests: 106.66 s, normal service; repair cost 14.84 s; the step-59 handoff pre-empted a frame 4.55 s from completion (confidence: high)
Per request (result.json `agent_stats.model_requests`, `*.response.json` usage, `*.stream.json`): latency 26.53 / 14.62 / 8.73 / 16.45 / 14.77 / 25.57 s; headers 1.90 / 1.49 / 3.16 / 1.70 / 1.87 / 3.26 s; first visible output 14.91 / 11.06 / 4.59 / 11.95 / 10.22 / 18.69 s; input tokens 3508 / 5460 / 5146 / 6045 / 7012 / 6002; output 1082 / 428 / 228 / 475 / 431 / 644; reasoning 258 / 187 / 0 / 188 / 141 / 255 (budget deltas in `*.result.json` equal the usage fields for all six). Reasoning phase (first visible − headers) per reasoning token: 0.050, 0.051, -, 0.054, 0.059, 0.061 s; visible output 57-77 tokens/s. H1 fit (6.6-6.9 + 0.051·reasoning + 0.007·visible + 0.019·input/1k) predicts 25.6-25.9 / 17.9-18.2 / 8.3-8.6 / 18.3-18.6 / 16.0-16.3 / 22.4-22.7 s; observed − fit midpoint = +0.78, −3.46, +0.29, −2.02, −1.34, +2.98 s (mean −0.46 s) → normal window. Server `completed_at − created_at` (1 s resolution): 24, 13, 7, 15, 14, 24 s; client-side wrapper beyond transport 0.81 s (request 1) and 0.09-0.10 s (others). Request #2 (`ProtocolRepairError`: "candidate queue: only held/released checkpoints have an object reference", events step 2) cost 14.62 s + the 0.22 s hold step = 14.84 s (7.1 % of online); request #3, issued after the repair prompt, used 0 reasoning tokens. Step 59 (online s): cadence job 17 (frame 59) captured/submitted 177.54; `scene_expired` handoff at 177.55 (job 16 age 20.05 s); request #6 started 177.77 and ended 203.35; job 17 generated 182.10 (+4.55 s after the handoff), published ≈182.53, never consumed; binding job 18 (frame 60, captured 177.77) submitted 203.35, generated 207.94, bound 208.37 at age 30.60 s → filter `scene_expired` (filter_wall 0.0115 s) → `_recover` found fingerprint 42435e4e already in `recoveries` (executor.py:496) → `_handoff` found it in `failed_segments` (executor.py:484-485) → terminal at 208.39 s. Codex's "frame59 would publish ~4.55 s later / ~182.08 s" is CONFIRMED for `generated_at_s`; the actual publish is ≈0.43 s later.

### F8 — `cadence_skipped = 51` is normal cadence suppression, not a failure count (confidence: high)
`act()` calls `_refresh` once per decision (executor.py:626); 5 of the 62 calls returned before `submit` (row 2: binding consumed with wait → executor.py:251-252; rows 5, 7, 49, 62: binding pending → :246-250). The other 57 reached `SceneService.submit` with `force=False`; `due = source_id − last_source_frame >= refresh_steps (10)` and unchanged targets suppressed 51 (scene.py V1 submit :55-59 → `cadence_skipped`), 6 went through (frames 0, 16, 26, 36, 46, 59). The 12 forced submits (5 bindings executor.py:378, 7 `_recover` refreshes :498) make 18 = `submitted` = `published`; `coalesced` 0, `max_pending` 1.

### F9 — Comparison with H1 (confidence: medium; H1 figures read from its own `result_summary.json`, not re-derived)
See the table in section 3.7. Headline: H1 completed the task in 304.8 s control+plan with 549 actions and 13+1 model calls (model 217.8 s = 71 %), i.e. 0.555 s per action overall and 0.158 s/action of non-model time including simulator stepping; V2-003 stopped after 208.4 s with 61 actions and 6 calls (model 51 %), 1.67 s/action of non-model time (3.42 s/action overall) and 48.6 mm of travel, 0 grasps, 0 forbidden contacts. The two are not comparable as completion times (one run completed, the other was terminated by harness logic at 208 s).

## 3. Numbers tables

### 3.1 Step-by-step timeline (deliverable 1). HOLD = observation-hold (10 rows), FRAG = fragment control step (51 rows), TERMINAL = the 62nd decision that produced no action. "perception wait+oh" = decision − model − filter (exact per row). Scene age/job = `motion_evidence.scene_age_s` and `scene_revision` (job number in snapshots.jsonl). cand → accepted → actual = |xyz| of the fragment's requested action ×0.1 m, the filter-accepted action ×0.1 m, and the measured end-effector translation.

| row | kind | online start-end (s) | dur (s) | model (s) | perception wait+oh (s) | filter (s)/calls | sim (s) | variant / scale | scene age (s) / job | cand -> accepted -> actual (mm) | events during this decision |
|---:|---|---|---:|---:|---:|---|---:|---|---|---|---|
| 1 | HOLD | 0.00-26.76 | 26.76 | 26.53 | 0 | 0.00/0 | 0.18 | - | - | - -> - -> 0.02 | model#1 26.53s ok / plan:segment_01 move_to_pose; segment_02 move_to_pose; segment_03 move_to_pose; segment_04 set_gripper; segment_05 move_relative[0.0, 0.0, 0.09] |
| 2 | HOLD | 26.76-30.84 | 4.08 | 0 | 3.91 | 0.00/0 | 0.13 | - | - | - -> - -> 0.01 | binding frame0 waited=True @30.66 / seg_start segment_01 @30.66 / cand0 UNAVAILABLE contact_depth_crossview_conflict @30.66 / handoff(candidates_unavailable) |
| 3 | HOLD | 30.84-45.68 | 14.84 | 14.62 | 0 | 0.00/0 | 0.15 | - | - | - -> - -> 0.01 | protocol_repair / model#2 14.62s ProtocolRepairError |
| 4 | HOLD | 45.68-54.64 | 8.96 | 8.73 | 0 | 0.00/0 | 0.15 | - | - | - -> - -> 0.01 | model#3 8.73s ok / plan:segment_01 move_to_pose[-0.1, -0.11, 0.65] |
| 5 | HOLD | 54.64-65.96 | 11.32 | 0 | 10.22 | 0.87/2 | 0.16 | - | - | - -> - -> 0.01 | seg_start segment_01 @54.67 / binding frame3 waited=True @59.66 / cand0 selected @59.66 / reobserve(local_observation_needed) @65.29 / cand0 UNAVAILABLE local_observation_needed @65.75 / handoff(local_observation_needed) |
| 6 | HOLD | 65.96-82.63 | 16.67 | 16.45 | 0 | 0.00/0 | 0.15 | - | - | - -> - -> 0.01 | model#4 16.45s ok / plan:segment_01 move_relative[0.0, -0.05, 0.0]; segment_02 move_to_pose[-0.09, -0.11, 0.64] |
| 7 | FRAG | 82.63-93.33 | 10.70 | 0 | 10.24 | 0.26/2 | 0.15 | scaled / 0.100 | 5.4 / j6 | 50.0 -> 5.00 -> 0.53 | seg_start segment_01 @82.65 / binding frame5 waited=True @87.50 / cand0 selected @87.50 / reobserve(scene_expired) @92.90 |
| 8 | FRAG | 93.33-93.85 | 0.51 | 0 | 0 | 0.29/1 | 0.15 | scaled / 0.101 | 5.8 / j6 | 49.5 -> 5.00 -> 1.04 |  |
| 9 | FRAG | 93.85-94.61 | 0.76 | 0 | 0 | 0.54/1 | 0.15 | scaled / 0.103 | 6.4 / j6 | 48.4 -> 5.00 -> 1.17 |  |
| 10 | FRAG | 94.61-95.09 | 0.48 | 0 | 0 | 0.27/1 | 0.15 | scaled / 0.106 | 7.1 / j6 | 47.3 -> 5.00 -> 1.22 |  |
| 11 | FRAG | 95.09-95.57 | 0.48 | 0 | 0 | 0.27/1 | 0.15 | scaled / 0.109 | 7.6 / j6 | 46.0 -> 5.00 -> 1.25 |  |
| 12 | FRAG | 95.57-96.05 | 0.48 | 0 | 0 | 0.27/1 | 0.16 | scaled / 0.112 | 8.1 / j6 | 44.8 -> 5.00 -> 1.26 |  |
| 13 | FRAG | 96.05-97.15 | 1.09 | 0 | 0 | 0.35/1 | 0.17 | scaled / 0.115 | 9.1 / j6 | 43.5 -> 5.00 -> 1.26 |  |
| 14 | FRAG | 97.15-97.63 | 0.49 | 0 | 0 | 0.28/1 | 0.15 | scaled / 0.118 | 9.6 / j6 | 42.3 -> 5.00 -> 1.26 |  |
| 15 | FRAG | 97.63-98.11 | 0.48 | 0 | 0 | 0.27/1 | 0.15 | scaled / 0.122 | 10.1 / j6 | 41.0 -> 5.00 -> 1.26 |  |
| 16 | FRAG | 98.11-98.63 | 0.51 | 0 | 0 | 0.29/1 | 0.16 | scaled / 0.126 | 10.6 / j6 | 39.8 -> 5.00 -> 1.26 |  |
| 17 | FRAG | 98.63-99.37 | 0.74 | 0 | 0 | 0.53/1 | 0.15 | scaled / 0.130 | 11.1 / j6 | 38.5 -> 5.00 -> 1.26 |  |
| 18 | FRAG | 99.37-99.88 | 0.51 | 0 | 0 | 0.30/1 | 0.15 | scaled / 0.134 | 11.9 / j6 | 37.2 -> 5.00 -> 1.26 |  |
| 19 | FRAG | 99.88-100.39 | 0.51 | 0 | 0 | 0.30/1 | 0.15 | scaled / 0.139 | 12.4 / j6 | 36.0 -> 5.00 -> 1.26 |  |
| 20 | FRAG | 100.39-100.94 | 0.55 | 0 | 0 | 0.33/1 | 0.16 | scaled / 0.144 | 12.9 / j6 | 34.7 -> 5.00 -> 1.26 |  |
| 21 | FRAG | 100.94-101.70 | 0.76 | 0 | 0 | 0.52/1 | 0.17 | scaled / 0.150 | 13.4 / j6 | 33.4 -> 5.00 -> 1.26 |  |
| 22 | FRAG | 101.70-102.20 | 0.50 | 0 | 0 | 0.28/1 | 0.16 | scaled / 0.155 | 14.2 / j6 | 32.2 -> 5.00 -> 1.26 |  |
| 23 | FRAG | 102.20-102.91 | 0.71 | 0 | 0 | 0.42/1 | 0.17 | scaled / 0.162 | 14.7 / j6 | 30.9 -> 5.00 -> 1.26 |  |
| 24 | FRAG | 102.91-104.37 | 1.46 | 0 | 0 | 1.19/1 | 0.20 | scaled / 0.169 | 15.4 / j6 | 29.7 -> 5.00 -> 1.26 |  |
| 25 | FRAG | 104.37-105.32 | 0.95 | 0 | 0 | 0.72/1 | 0.17 | scaled / 0.176 | 16.9 / j6 | 28.4 -> 5.00 -> 1.26 |  |
| 26 | FRAG | 105.32-106.41 | 1.08 | 0 | 0 | 0.48/1 | 0.15 | scaled / 0.184 | 18.2 / j6 | 27.1 -> 5.00 -> 1.26 |  |
| 27 | FRAG | 106.41-106.91 | 0.51 | 0 | 0 | 0.28/1 | 0.15 | scaled / 0.193 | 18.9 / j6 | 25.9 -> 5.00 -> 1.26 |  |
| 28 | FRAG | 106.91-107.51 | 0.60 | 0 | 0 | 0.39/1 | 0.15 | scaled / 0.203 | 8.3 / j7 | 24.6 -> 5.00 -> 1.26 |  |
| 29 | FRAG | 107.51-108.12 | 0.61 | 0 | 0 | 0.38/1 | 0.15 | scaled / 0.214 | 8.9 / j7 | 23.4 -> 5.00 -> 1.26 |  |
| 30 | FRAG | 108.12-109.12 | 1.00 | 0 | 0 | 0.78/1 | 0.16 | scaled / 0.226 | 9.5 / j7 | 22.1 -> 5.00 -> 1.26 |  |
| 31 | FRAG | 109.12-109.71 | 0.58 | 0 | 0 | 0.37/1 | 0.15 | scaled / 0.240 | 10.5 / j7 | 20.8 -> 5.00 -> 1.26 |  |
| 32 | FRAG | 109.71-110.40 | 0.69 | 0 | 0 | 0.48/1 | 0.15 | scaled / 0.255 | 11.1 / j7 | 19.6 -> 5.00 -> 1.26 |  |
| 33 | FRAG | 110.40-112.54 | 2.14 | 0 | 0 | 1.57/1 | 0.15 | scaled / 0.273 | 11.8 / j7 | 18.3 -> 5.00 -> 1.26 |  |
| 34 | FRAG | 112.54-113.69 | 1.15 | 0 | 0 | 0.93/1 | 0.15 | scaled / 0.293 | 13.9 / j7 | 17.1 -> 5.00 -> 1.26 |  |
| 35 | FRAG | 113.69-114.25 | 0.56 | 0 | 0 | 0.34/1 | 0.15 | scaled / 0.316 | 15.1 / j7 | 15.8 -> 5.00 -> 1.26 |  |
| 36 | FRAG | 114.25-114.81 | 0.56 | 0 | 0 | 0.34/1 | 0.15 | scaled / 0.343 | 7.8 / j8 | 14.6 -> 5.00 -> 1.26 |  |
| 37 | FRAG | 114.81-115.39 | 0.58 | 0 | 0 | 0.36/1 | 0.15 | scaled / 0.376 | 8.4 / j8 | 13.3 -> 5.00 -> 1.26 |  |
| 38 | FRAG | 115.39-116.37 | 0.98 | 0 | 0 | 0.64/1 | 0.26 | scaled / 0.415 | 9.0 / j8 | 12.1 -> 5.00 -> 1.26 |  |
| 39 | FRAG | 116.37-116.92 | 0.55 | 0 | 0 | 0.34/1 | 0.15 | scaled / 0.463 | 10.0 / j8 | 10.8 -> 5.00 -> 1.25 |  |
| 40 | FRAG | 116.92-117.52 | 0.60 | 0 | 0 | 0.39/1 | 0.15 | scaled / 0.524 | 10.5 / j8 | 9.5 -> 5.00 -> 1.25 |  |
| 41 | FRAG | 117.52-118.49 | 0.97 | 0 | 0 | 0.70/1 | 0.20 | scaled / 0.603 | 11.1 / j8 | 8.3 -> 5.00 -> 1.25 |  |
| 42 | FRAG | 118.49-119.19 | 0.70 | 0 | 0 | 0.45/1 | 0.16 | scaled / 0.710 | 12.1 / j8 | 7.0 -> 5.00 -> 1.25 |  |
| 43 | FRAG | 119.19-120.89 | 1.70 | 0 | 0 | 1.27/1 | 0.18 | scaled / 0.863 | 12.8 / j8 | 5.8 -> 5.00 -> 1.25 |  |
| 44 | FRAG | 120.89-121.96 | 1.08 | 0 | 0 | 0.78/1 | 0.16 | nominal / 1.000 | 14.5 / j8 | 4.5 -> 4.55 -> 1.20 |  |
| 45 | FRAG | 121.96-122.55 | 0.59 | 0 | 0 | 0.37/1 | 0.15 | nominal / 1.000 | 15.5 / j8 | 0.0 -> 0.00 -> 0.67 |  |
| 46 | FRAG | 122.55-123.49 | 0.94 | 0 | 0 | 0.71/1 | 0.15 | scaled / 0.030 | 16.1 / j8 | 82.8 -> 2.50 -> 0.39 | segment_result succeeded / checkpoint passed / seg_start segment_02 @122.57 / cand0 selected @122.58 / rejected options: scaled:external_or_robot_constraint |
| 47 | HOLD | 123.49-137.09 | 13.60 | 0 | 12.03 | 1.36/3 | 0.15 | - | - | - -> - -> 0.25 | reobserve(local_candidate_blocked) @132.95 / reobserve(local_candidate_blocked) @136.59 / cand0 UNAVAILABLE local_candidate_blocked @136.89 / handoff(local_candidate_blocked) |
| 48 | HOLD | 137.09-152.09 | 15.01 | 14.77 | 0 | 0.00/0 | 0.17 | - | - | - -> - -> 0.04 | model#5 14.77s ok / plan:segment_01 move_relative[0.0, -0.045, 0.0] |
| 49 | FRAG | 152.09-157.48 | 5.39 | 0 | 4.77 | 0.38/1 | 0.16 | local_tangent / 0.056 | 19.8 / j13 | 45.0 -> 2.50 -> 0.23 | seg_start segment_01 @152.12 / binding frame47 waited=True @156.89 / cand0 selected @156.90 / rejected options: scaled:external_or_robot_constraint;scaled:external_or_robot_constraint |
| 50 | FRAG | 157.48-170.94 | 13.46 | 0 | 11.16 | 2.08/5 | 0.15 | local_tangent / 0.057 | 12.5 / j16 | 43.9 -> 2.50 -> 0.39 | reobserve(scene_expired) @162.38 / reobserve(local_observation_needed) @165.96 / reobserve(local_observation_needed) @169.58 / cand0 UNAVAILABLE local_observation_needed @170.01 / cand1 selected @170.01 / rejected options: rotation_first:unresolved_swept_region;translation_first:unresolved_swept_region |
| 51 | FRAG | 170.94-171.82 | 0.88 | 0 | 0 | 0.50/1 | 0.15 | scaled / 0.029 | 13.5 / j16 | 43.6 -> 1.25 -> 0.30 |  / rejected options: scaled:unresolved_swept_region;scaled:unresolved_swept_region |
| 52 | FRAG | 171.82-172.60 | 0.78 | 0 | 0 | 0.56/1 | 0.15 | rotation_first / 0.115 | 14.4 / j16 | 43.4 -> 0.00 -> 0.13 |  / rejected options: scaled:unresolved_swept_region;scaled:unresolved_swept_region |
| 53 | FRAG | 172.60-173.28 | 0.68 | 0 | 0 | 0.46/1 | 0.15 | rotation_first / 0.116 | 15.1 / j16 | 43.2 -> 0.00 -> 0.03 |  / rejected options: scaled:unresolved_swept_region;scaled:unresolved_swept_region |
| 54 | FRAG | 173.28-173.98 | 0.70 | 0 | 0 | 0.49/1 | 0.15 | rotation_first / 0.116 | 15.8 / j16 | 43.2 -> 0.00 -> 0.00 |  / rejected options: scaled:unresolved_swept_region;scaled:unresolved_swept_region |
| 55 | FRAG | 173.98-174.71 | 0.72 | 0 | 0 | 0.50/1 | 0.15 | rotation_first / 0.116 | 16.5 / j16 | 43.2 -> 0.00 -> 0.00 |  / rejected options: scaled:unresolved_swept_region;scaled:unresolved_swept_region |
| 56 | FRAG | 174.71-175.39 | 0.69 | 0 | 0 | 0.48/1 | 0.15 | rotation_first / 0.116 | 17.2 / j16 | 43.2 -> 0.00 -> 0.00 |  / rejected options: scaled:unresolved_swept_region;scaled:unresolved_swept_region |
| 57 | FRAG | 175.39-176.09 | 0.69 | 0 | 0 | 0.48/1 | 0.15 | rotation_first / 0.116 | 17.9 / j16 | 43.2 -> 0.00 -> 0.00 |  / rejected options: scaled:unresolved_swept_region;scaled:unresolved_swept_region |
| 58 | FRAG | 176.09-176.78 | 0.69 | 0 | 0 | 0.48/1 | 0.15 | rotation_first / 0.116 | 18.6 / j16 | 43.2 -> 0.00 -> 0.00 |  / rejected options: scaled:unresolved_swept_region;scaled:unresolved_swept_region |
| 59 | FRAG | 176.78-177.52 | 0.73 | 0 | 0 | 0.51/1 | 0.15 | rotation_first / 0.116 | 19.3 / j16 | 43.2 -> 0.00 -> 0.00 |  / rejected options: scaled:unresolved_swept_region;scaled:unresolved_swept_region |
| 60 | HOLD | 177.52-177.76 | 0.24 | 0 | 0 | 0.00/1 | 0.16 | - | - | - -> - -> 0.00 | cand1 UNAVAILABLE scene_expired @177.55 / handoff(scene_expired) |
| 61 | HOLD | 177.76-203.53 | 25.77 | 25.57 | 0 | 0.00/0 | 0.13 | - | - | - -> - -> 0.00 | model#6 25.57s ok / plan:segment_01 move_relative[0.0, -0.035, 0.015]; segment_02 move_to_pose |
| 62 | TERMINAL | 203.53-208.39 | 4.86 | 0 | 4.83 | 0.01/1 | 0.00 | - | - | - | seg_start segment_01 @203.55 / binding frame60 waited=True @208.37 / cand0 selected @208.37 / cand0 UNAVAILABLE scene_expired @208.39 / handoff(scene_expired) / TERMINAL blocked |

### 3.2 Perception jobs (deliverable 5). Submit/processing/queue are reconstructions (binding jobs: `model_request` event time; cadence jobs: capture time; forced refreshes: preceding `candidate_selected`/`local_reobserve`/`feedback` event, a lower bound). Publish ≈ generated + 0.43 s.

| job | frame | kind | captured (online s) | submitted est. | generated | processing est. (s) | queue wait est. | gen-captured (s) | SAM | DA3 | geom | untimed remainder | cache (seg/depth) | publish interval (s) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | 0 | cadence/refresh_steps | 0.00 | 0.00 | 7.37 | 7.37 | 0.00 | 7.37 | 1.46 | 0.53 | 0.36 | 5.02 | miss/miss | - |
| 2 | 0 | binding(after model #1) | 0.00 | 26.55 | 30.23 | 3.68 | 0.00 | 30.23 | 0.71 | 0.00 | 0.00 | 2.97 | miss/hit | 22.86 |
| 3 | 3 | binding(after model #3) | 45.71 | 54.44 | 59.24 | 4.80 | 0.00 | 13.53 | 1.19 | 0.35 | 0.29 | 2.97 | miss/miss | 29.01 |
| 4 | 4 | forced_refresh(_recover) | 60.07 | 59.66 | 64.88 | 5.21 | 0.00 | 4.81 | 0.88 | 0.24 | 0.39 | 3.71 | miss/miss | 5.64 |
| 5 | 5 | binding(after model #4) | 65.98 | 82.42 | 87.06 | 4.64 | 0.00 | 21.09 | 1.11 | 0.22 | 0.29 | 3.02 | miss/miss | 22.19 |
| 6 | 6 | forced_refresh(_recover) | 87.52 | 87.50 | 92.48 | 4.98 | 0.00 | 4.96 | 0.93 | 0.22 | 0.31 | 3.53 | miss/miss | 5.42 |
| 7 | 16 | cadence/refresh_steps | 98.64 | 98.64 | 105.99 | 7.35 | 0.00 | 7.35 | 2.34 | 0.52 | 0.41 | 4.08 | miss/miss | 13.50 |
| 8 | 26 | cadence/refresh_steps | 106.43 | 106.43 | 113.26 | 6.82 | 0.00 | 6.82 | 1.89 | 0.47 | 0.42 | 4.05 | miss/miss | 7.27 |
| 9 | 36 | cadence/refresh_steps | 114.82 | 114.82 | 122.05 | 7.22 | 0.00 | 7.22 | 2.12 | 0.34 | 0.46 | 4.31 | miss/miss | 8.79 |
| 10 | 46 | cadence/refresh_steps | 123.50 | 123.50 | 128.76 | 5.26 | 0.00 | 5.26 | 1.44 | 0.38 | 0.42 | 3.03 | miss/miss | 6.71 |
| 11 | 46 | forced_refresh(_recover) | 123.50 | 123.47 | 132.52 | 3.33 | 5.71 | 9.01 | 0.00 | 0.00 | 0.00 | 3.33 | hit/hit | 3.75 |
| 12 | 46 | forced_refresh(_recover) | 123.50 | 132.95 | 136.14 | 3.19 | 0.00 | 12.64 | 0.00 | 0.00 | 0.00 | 3.19 | hit/hit | 3.62 |
| 13 | 47 | binding(after model #5) | 137.10 | 151.87 | 156.47 | 4.60 | 0.00 | 19.36 | 1.27 | 0.20 | 0.29 | 2.83 | miss/miss | 20.33 |
| 14 | 49 | forced_refresh(_recover) | 157.50 | 157.47 | 161.94 | 4.47 | 0.00 | 4.44 | 1.17 | 0.23 | 0.31 | 2.76 | miss/miss | 5.47 |
| 15 | 49 | forced_refresh(_recover) | 157.50 | 162.38 | 165.54 | 3.16 | 0.00 | 8.04 | 0.00 | 0.00 | 0.00 | 3.16 | hit/hit | 3.60 |
| 16 | 49 | forced_refresh(_recover) | 157.50 | 165.96 | 169.16 | 3.19 | 0.00 | 11.65 | 0.00 | 0.00 | 0.00 | 3.19 | hit/hit | 3.61 |
| 17 | 59 | cadence/refresh_steps | 177.54 | 177.54 | 182.10 | 4.56 | 0.00 | 4.56 | 1.30 | 0.20 | 0.29 | 2.77 | miss/miss | 12.95 |
| 18 | 60 | binding(after model #6) | 177.77 | 203.35 | 207.94 | 4.60 | 0.00 | 30.17 | 1.29 | 0.23 | 0.29 | 2.80 | miss/miss | 25.84 |

Publish-to-publish intervals: 22.86, 29.01, 5.64, 22.19, 5.42, 13.50, 7.27, 8.79, 6.71, 3.75, 3.62, 20.33, 5.47, 3.60, 3.61, 12.95, 25.84 s. Untimed remainder = processing − (SAM+DA3+geometry).

### 3.3 Model requests (deliverable 6)

| # | row | status | start-end (online s) | latency (s) | headers (s) | first visible (s) | output gen (s) | input tok | output tok | reasoning tok | visible tok | visible tok/s | s per reasoning tok | H1 fit (s) | obs - fit (s) | server created->completed (s) |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 1 | 1 | accepted | 0.02-26.55 | 26.53 | 1.90 | 14.91 | 10.67 | 3508 | 1082 | 258 | 824 | 77.3 | 0.050 | 25.6-25.9 | 0.78 | 24 |
| 2 | 3 | protocol_repair | 30.86-45.49 | 14.62 | 1.49 | 11.06 | 3.31 | 5460 | 428 | 187 | 241 | 72.9 | 0.051 | 17.9-18.2 | -3.46 | 13 |
| 3 | 4 | accepted | 45.71-54.44 | 8.73 | 3.16 | 4.59 | 3.97 | 5146 | 228 | 0 | 228 | 57.4 | - | 8.3-8.6 | 0.29 | 7 |
| 4 | 6 | accepted | 65.98-82.42 | 16.45 | 1.70 | 11.95 | 4.15 | 6045 | 475 | 188 | 287 | 69.2 | 0.054 | 18.3-18.6 | -2.02 | 15 |
| 5 | 48 | accepted | 137.10-151.87 | 14.77 | 1.87 | 10.22 | 4.28 | 7012 | 431 | 141 | 290 | 67.8 | 0.059 | 16.0-16.3 | -1.34 | 14 |
| 6 | 61 | accepted | 177.77-203.35 | 25.57 | 3.26 | 18.69 | 6.26 | 6002 | 644 | 255 | 389 | 62.1 | 0.061 | 22.4-22.7 | 2.98 | 24 |

### 3.4 Key numbers (deliverable summary)

| quantity | value | source / computation |
|---|---:|---|
| online wall | 208.387 s | result.json `online_wall_s`; trace policy_terminal `online_wall_s` 208.3872 |
| model / perception wait / filter / sim / rest | 106.66 / 57.09 / 29.18 / 9.59 / 5.87 s | F1 |
| binding waits (5, all waited) | 23.34 s (3.90, 5.00, 4.85, 4.77, 4.83) | events `segment_started`→`source_binding`; row 2 from decision start |
| unnecessary binding waits (steps 6, 48, 61) | 14.45 s | F2; executor.py:410-443 |
| forced-refresh waits (7 jobs) | 33.8 s | per-row waits minus bindings (rows 5, 7, 47, 50) |
| identical-frame re-processing inside those | ≈13.3 s | F3 (jobs 11, 12, 15, 16) |
| save (`generated_at_s` → consumer event) | 0.427 s median (0.415-0.450, n=12) | F3 |
| full-job processing (main thread blocked) | 4.47-5.26 s (mean 4.79, n=9) | F3 |
| cadence job processing during control | 6.82-7.35 s (n=3) | F3 |
| cached re-job processing | 3.16-3.33 s (n=4) | F3 |
| scene age at 51 dispatched commands | min 5.40 / median 12.38 / max 19.81 s | trace `scene_age_s` |
| filter calls with age > 5 s | 62 of 63 | F4 |
| accepted command capped at 5.00 mm | 47 of 51 (37 of 39 in the completed segment) | trace `accepted_action`×0.1 m |
| completed segment path / steps / time | 47.37 mm / 39 / 39.92 s (29.22 s rows 8-45) | F5 |
| mm per step / mm per s | 1.21 / 1.19 (1.60 rows 8-45) | F5 |
| OSC realisation (actual / commanded per step) | 0.252 median | F5 |
| Σ requested / commanded / actual in segment | 1054.2 / 189.5 / 47.37 mm | F5 |
| whole-run net displacement / path | 48.57 / 49.22 mm | trace before/after states |
| steps with < 0.2 mm motion | 17 of 61 (9 holds + rows 52-59) | F5 |
| rotation-only stall rows 52-59 | 5.70 s, ≤0.13 mm each | F5 |
| pure control step period | 0.765 s mean, 0.693 p50 (n=48) | F6 |
| filter per accepted / rejected call | 0.502 / 0.300 s mean | result.json `motion.timing.latency` |
| filter while worker idle / busy (rows 8-45) | 0.319 / 0.576 s mean | F6 |
| model latency per request | 26.53, 14.62, 8.73, 16.45, 14.77, 25.57 s | F7 |
| obs − H1 fit | +0.78, −3.46, +0.29, −2.02, −1.34, +2.98 s | F7 |
| protocol-repair cost | 14.84 s (7.1 %) | F7 |
| step-59: job 17 completion after handoff | +4.55 s generated (+≈4.98 s published) | F7 |
| scene age at terminal filter call | 30.61 s (job 17 would have been 30.85 s) | events step 61 |
| cadence_skipped | 51 of 57 non-forced submits | F8 |

### 3.5 Partition of the perception wait by cause (deliverable 2)

| cause | s | share of 57.09 | notes |
|---|---:|---:|---|
| initial scene wait | 0 | 0 | first decision did not wait (scene None, need_model True → `_refresh(wait=False)`, executor.py:626); first wait was the plan-#1 binding at row 2 |
| source bindings needed by the executed candidate (steps 1, 4) | 8.90 | 15.6 % | grounding (step 1); anchor correction with zero delta (step 4) |
| source bindings not read by the executed candidate (steps 6, 48, 61) | 14.45 | 25.3 % | `move_relative` path; two of the three bound scenes were already > 20 s old |
| forced refreshes that produced a new frame (jobs 4, 6, 11*, 14) | ≈20.5 | ≈36 % | *job 11's 9.0 s includes ≈5.3 s waiting behind the identical in-flight job 10 |
| forced refreshes of a byte-identical frame (jobs 12, 15, 16 + job 11's redundant 3.75 s) | ≈13.3 | ≈23 % | zero evidence change (hash-identical arrays) |
| overhead (anchors, logging) | ≈0.1-0.2 | <0.5 % | |

### 3.6 Per-step cost comparison (deliverable 3)

| item | V2-003 pure control step (n=48) | brief: H1 | brief: uc7.2 target |
|---|---|---|---|
| filter (decision) | 0.505 s mean / 0.455 p50 / 1.574 max | — | — |
| simulator step | 0.158 s | (included in H1 figures) | — |
| feedback + recording + status + trace + other | ≈0.10 s | — | — |
| non-simulator overhead per step | ≈0.61 s mean (0.54 p50) | 0.28-0.40 s | 0.05 s |
| total step period | 0.765 s mean / 0.693 p50 | — | — |

### 3.7 H1 vs V2-003 (deliverable 7; honestly labelled: completed run vs incomplete run)

| quantity | H1 uc7.1 transit100 T04 (completed run; result_summary.json) | V2 run 003 (incomplete run) |
|---|---|---|
| outcome | success (libero_success=True), grasp reached | blocked at step 61; 0 gripper closures, 0 grasp attempts; raw/strict false |
| run completeness | completed run | incomplete run (terminated by harness logic) |
| wall (wrapper/launch total) | 402.1 s (total_wrapper_wall_s) | 242.3 s (launch_total_wall_s) |
| control + plan | 304.8 s (control_without_video_s 287.3 + initial_plan_model_s 17.5) | 208.39 s online wall (includes perception waits; video is asynchronous) |
| actions | 549 | 61 (51 fragment + 10 observation-hold) |
| model requests | 13 execution + 1 initial plan | 6 (5 accepted plans + 1 protocol repair) |
| model time | 217.8 s (execution_model_pipeline_s 200.3 + initial plan 17.5) = 71% of control+plan | 106.66 s = 51.2% of online wall |
| mean model latency | 15.4 s (execution calls) | 17.78 s |
| non-model time per action | 0.158 s/action incl. simulator stepping ((control_without_video - execution model)/steps) | 1.67 s/action incl. perception waits; 0.77 s/step on the 48 pure control steps (filter 0.51 + sim 0.16 + other 0.10) |
| perception waits | n/a (no foundation-vision pipeline; model-written obstacle boxes) | 57.09 s = 27.4% |
| end-effector travel | reached the mug (grasp), per brief; not recomputed here | net 48.6 mm; one 50 mm nominal segment completed (47.4 mm path, 39 steps) |
| forbidden contacts (evaluator) | palm-on-target contacts recorded (per brief) | 0 forbidden contact points (terminal_evaluator_status.json) |

## 4. What I could not verify / caveats

- The online-time zero T0 = 1928163.7110 on the monotonic clock was estimated from the 51 accepted filter calls (`captured_at_s + scene_age_s + remaining in-row timings − online_wall_s`; spread 1928163.660-1928163.726, median used) and is consistent with the `terminal` event (policy `started_at` 1928163.7096) and the feedback events (median 1928163.699, a lower bound). Event-derived online times carry ±0.03 s.
- Individual wait-episode durations (section 3.5, F2) are event-interval estimates; each forced-refresh interval includes one rejected filter call (0.3-0.5 s, not individually logged). Only the per-row totals (decision − model − filter) are exact.
- Submit times of forced-refresh jobs are not logged; I used the preceding event as a lower bound. The queue wait of job 11 behind job 10 (≈5.7 s) follows from job 10's publish time and `max_pending = 1`, but is a reconstruction.
- The 0.43 s `generated_at_s` → publish gap is attributed to `_save` (`np.savez_compressed` of 4.0-4.3 MB) by code order (scene.py V1 `_loop`; V2 `_save` :503-535); it was not profiled. GIL/CPU contention (F6) is inferred from timing coincidence, not measured.
- Commanded-mm values assume the live OSC scale 0.1 m per unit action (code + metadata key); the run directory contains no post-reset controller dump (`terminal_observation.json` holds only images/state; `simulator.json` is pre-reset). Actual-mm values do not depend on this.
- H1 figures: `result_summary.json` of `agent_speedup_v2_uc71_can_obstacle_transit100_t04_20261103_001` gives control_without_video 287.3 s + initial plan 17.5 s = 304.8 s, 549 steps, 13 execution + 1 plan calls, execution model pipeline 200.3 s. Its implied non-model time of 0.158 s/action (including simulator stepping) is lower than the brief's "0.28-0.40 s/step overhead"; I did not reconcile H1's accounting fields. "Reached a grasp" and "palm-on-target contacts" are taken from the brief.
- Cause of the 0.53 s (row 13) and 0.41 s (row 26) "other" spikes is unknown (`status_write` max 0.516 s is a candidate).
- result.json reports `near_zero_arm_motion_steps` 7 (fragment) / 9 (hold); my 8 / 9 use a 0.2 mm threshold; the telemetry threshold was not checked.
- The counterfactual "6.8 mm/step at scale 1.0" is arithmetic (median candidate × median realisation) and ignores OSC saturation, the response model, and that the candidate shrinks as the goal is approached.
- Nothing is claimed about what would have happened after step 61.

## 5. Scripts and outputs

- `/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/scripts/timeline_speed_main.py` — all numbers (partition, waits, jobs, ages, motion, per-step cost, requests, step-59); writes `tables/timeline_speed_summary.json`, `tables/timeline_speed_steps.{json,csv}`.
- `/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/scripts/timeline_speed_tables.py` — markdown tables (`tables/timeline_table.md`, `jobs_table.md`, `requests_table.md`, `h1_comparison.md`).
- `/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/scripts/timeline_speed_figures.py` — figures: `figures/timeline_speed_gantt.png` (where the 208 s went, with the perception-worker lane), `figures/timeline_speed_motion.png` (requested vs commanded vs actual per step, scene age, filter wall by variant), `figures/timeline_speed_perception_jobs.png` (timed vs untimed worker cost per job), `figures/timeline_speed_step_period.png` (per-step cost vs H1/uc7.2 reference lines).
- npz identity check (inline, reproducible): `sha256(np.ascontiguousarray(z['scene_points']).tobytes())` over `vision/scene_*.npz`.
- Interpreter: `/workspace/gpt_field/.venv-foundation-vision/bin/python -I`.
