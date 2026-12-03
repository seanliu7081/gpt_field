# V3 in code, its four revisions, and how it maps onto the plan (agent: v3_arch_plan)

Written 2026-11-11. Read-only analysis: no simulator, no model call, no GPU. Every number comes from the scripts listed in section 8. Nothing was written under `/workspace/gpt_field` or the H1 package (Python ran with `-I -B`).

**Conventions**

- `R1/` = `/workspace/gpt_field/runs/foundation_vision_harness_V3_t04_can_obstacle_001/source_at_launch/` (frozen r1). `V3/` = `R1/src/gpt_field/foundation_vision_harness_V3/`. `SH/` = `R1/src/gpt_field/` (shared modules). Line numbers are r1 unless tagged `[r3]` or `[r4]`.
- "Plan" = `/workspace/gpt_field/reports/harness_analysis_20261108/IMPLEMENTATION_PLAN.md` (cited as `PLAN:line`).
- **(H)** marks what the harness logged or predicted; **(E)** marks what the evaluator physically recorded.
- Run names are shortened: `t04_001` = `foundation_vision_harness_V3_t04_can_obstacle_001`, and so on.

---

## 0. Findings first

1. **V3's execution path is H1's fragment executor, one segment at a time.** r1's `fragments.py`, `routing.py`, `fine_distance_planner.py`, `contact_skills.py`, `action.py` and `agent_speedup_v2_client.py` are byte-identical to the H1 package at commit `3cc84ac`. On 339 recorded activations V3's `RoutedFragment` dispatches bit-identical first actions to H1's `FragmentSequencePrimitive`. What V3 adds is around that executor: a one-request batched protocol, a per-step robot guard, an on-demand measure tool, and honest termination and scoring.
2. **The router never planned a detour.** Across 188 recorded transit stages (15 runs), 180 routes were straight segments, one was a 0.5 mm-deviation search result, and 7 were refused at stage entry. Three more were refused while tracking. H1's own T04 reference also has 0 detours. In practice the point router over model-written boxes is a veto.
3. **r3 and r4 tune a grid; an exact distance test gives the same result for free.** Replaying all 188 recorded stages offline (188 of 188 recorded outcomes reproduced): 13 refusals at 20 mm, 8 at 5 mm, 6 at 1 mm. The 6 that remain are starts 1.6 to 9.4 mm inside the model's own clearance margin, which no grid removes. The 1 mm grid costs up to 92 ms per tracked step in the live r4 run, and 50 steps exceeded the 50 ms control period.
4. **98 of 259 model requests (37.8 %, 1,274.8 s) were triggered by the executor itself**: 56 stall handoffs, 32 step-budget handoffs, 10 router refusals. Of the 32 budget handoffs, 30 are V3's own hard-coded `open16`: every gripper opening from a grasp ran out of its 16-step budget, with a batch still queued behind it.
5. **RobotGuard never fired**: 10,342 calls, 0 rejections, 20 to 25 ms per call. That is about 80 % of V3's harness-side per-step time.
6. **The measure tool is used but expensive as built**: 44 measure requests cost 44 extra model round trips (1,121.8 s of follow-up latency) plus 243.1 s of tool time, 97 % of which is lazy weight loading. Together that is 21.9 % of all online time.
7. **Scoring is honest but stricter than the plan.** V3 requires raw and strict at the finish instant and again after the hold. Two r1 runs (t04_001, t08_001) fail only because `at_rest` was false at the finish instant; both pass raw and strict after the hold.
8. **Rules check**: instructions and schema carry no task or benchmark nouns and no evaluator fields; no CLI flag tunes the harness per task. But none of V3's added numbers has a recorded source, and r2 to r4 were each written after a single run of the previous revision.
9. **Judgement**: r1 is the sound base. Adopt the batched protocol, the termination and scoring flow (scored per UD-05), the source freeze, the bounded context and the measure tool's geometry core. Replace the model-box router, the grid tuning, the fixed primitive budgets and the lazy in-process perception.

![Router refusals by grid and per-step tracking cost](/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/figures/v3_arch_plan_router_grid.png)

![What triggered each model request](/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/figures/v3_arch_plan_call_triggers.png)

### Fifteen runs, re-derived

All values agree with the first-pass numbers in the brief. Chronology is from the first model response's `created_at` in each run's request log (file times were not used).

| Run | Rev | First response (UTC) | End | Online s | Actions | Calls | Raw at finish (E) | Strict at finish (E) | Raw after hold (E) | Strict after hold (E) | V3 `strict_success` | Forbidden samples (E) | Contact episodes (E) |
|---|---|---|---|---:|---:|---:|---|---|---|---|---|---:|---:|
| t04_001 | r1 | 11-09 21:01 | finish | 243.8 | 459 | 15 | T | **F** | T | T | F | 0 | 0 |
| t08_001 | r1 | 11-09 21:36 | finish | 260.6 | 476 | 13 | T | **F** | T | T | F | 53 | 1 |
| t07_001 | r1 | 11-10 03:37 | finish | 358.2 | 510 | 17 | T | T | T | T | T | 3,065 | 4 |
| t04_002 | r2 | 11-10 04:31 | finish | 405.5 | 757 | 18 | T | T | T | T | T | 0 | 0 |
| t04_003 | r3 | 11-10 05:41 | finish | 373.2 | 649 | 15 | T | T | T | T | T | 13 | 2 |
| t04_004 | r4 | 11-10 06:28 | finish | 558.0 | 757 | 21 | T | T | T | T | T | 41 | 1 |
| t04_005 | r3 | 11-10 07:44 | finish | 325.2 | 561 | 16 | F | T | F | T | F | 1,023 | 1 |
| t04_006 | r1 | 11-10 07:55 | finish | 320.0 | 563 | 18 | F | F | F | F | F | 1,064 | 3 |
| t08_002 | r3 | 11-10 08:05 | user stop | 1,041.3 | 1,278 | 28 | F | F | n/a | n/a | F | 13,812 | 8 |
| t04_007 | r3 | 11-10 16:07 | finish | 511.3 | 832 | 18 | F | T | F | T | F | 0 | 0 |
| t08_003 | r3 | 11-10 16:17 | user stop | 489.1 | 935 | 20 | F | F | n/a | n/a | F | 4,612 | 2 |
| t04_008 | r1 | 11-10 16:35 | finish | 279.1 | 474 | 16 | T | T | T | T | T | 4 | 1 |
| t08_004 | r1 | 11-10 16:40 | finish | 240.1 | 504 | 12 | T | T | T | T | T | 565 | 2 |
| t04_009 | r2 | 11-10 16:52 | finish | 366.8 | 700 | 17 | F | T | F | T | F | 18 | 1 |
| t08_005 | r2 | 11-10 16:59 | finish | 449.8 | 936 | 15 | T | T | T | T | T | 874 | 4 |

- Sources: `result.json#/status`, `#/online_wall_s`, `#/steps`, `#/agent_stats/model_decisions`, `#/raw_success_at_terminal`, `#/strict_success_at_terminal`, `#/raw_success_after_same_gripper_hold`, `#/strict_success_after_same_gripper_hold`, `#/strict_success`; `trial/terminal_evaluator_status.json#/collision/counts/forbidden_contact_points`.
- "Contact episodes" is my grouping of the per-step evaluator counters in `trial/trace.jsonl` (`evaluator.collision.counts`): consecutive steps with new forbidden samples form one episode. The 25,144 samples collapse into 30 episodes.
- Totals: 13 finishes; V3 `strict_success` 7; raw at finish 9; raw and strict after the hold 9; strict after the hold 12.

---

## 1. r1 architecture

### 1.1 Control loop

`execute_episode` (`V3/runner.py:62-353`) is the whole loop. It has no step, time or call cap (`V3/runner.py:72`), and the launcher refuses a capped subscription configuration (`R1/scripts/evaluate_foundation_vision_harness_V3.py:108-109`).

Per iteration (`V3/runner.py:162-242`):

1. Operator stop file check (`:163-164`).
2. If the policy already holds a terminal claim, break (`:165-169`).
3. `policy.act(observation)`, timed as `decision` (`:171-185`).
4. If the policy became terminal inside `act`, break and withhold the action (`:190-195`).
5. Validate seven finite normalised controls (`:196-198`); submit a video frame; `sim.step(action)`, timed as `simulator_step` (`:205-210`).
6. `policy.observe_transition(before, decision, observation)`, timed as `feedback` (`:213-221`).
7. Read the evaluator status. Raw success is only recorded as `first_raw_success` (`:226-229`); it never ends control. The trace row is appended with the evaluator fields (`:230-238`).

Start-up guards: `stop_on_success` must be false (`:130-131`, launcher `:112`); an oracle-enabled simulator is refused (`:133-134`); the reset observation must match the frozen SHA before any model call (`:150-151`).

Inside the policy (`V3/executor.py`):

- `act` (`:265-302`): if `need_model`, call `_ask` (`:280-281`). Then at most three activation attempts (`:284-302`): activate the next segment, get the primitive's action, pass it through `RobotGuard.filter` (`:289-296`), commit and return it (`:297-299`).
- When the policy has nothing to execute (terminal, or `need_model` still true after a `measure` answer or a stage-entry refusal), it returns a zero-motion **hold action that is really stepped in the simulator** (`:261-263`, `:286`). Recorded hold steps: 51 = 44 measure answers + 7 stage-entry refusals.
- `observe_transition` (`:304-346`) feeds the primitive and the guard, counts grasp attempts on open-to-close transitions (`:307-315`), and on segment completion either continues, hands off at a checkpoint (`:333-339`) or reports `batch_complete` (`:340-341`).

### 1.2 Protocol and schema

One request kind, `harness`, with a strict JSON schema (`V3/protocol.py:38-64`; `V3/client.py:191-200`). There is no separate plan call.

| Field | Content | Lines |
|---|---|---|
| `status` | `execute`, `measure`, `finish`, `blocked` | `protocol.py:60` |
| `why` | 1 to 500 characters, required | `protocol.py:61` |
| `obstacle_map` | null, or 0 to 4 boxes (`lower_xyz_m`, `upper_xyz_m`, world metres) plus `clearance_m` 0 to 0.20. The schema is copied from H1's `execution_schema()` | `protocol.py:58`, `SH/agent_speedup_v2_user_check_fragments.py:54-59` |
| `segments` | 0 to 24; each has `object`, `checkpoint` (null or `observe`/`held`/`released` plus object) and 1 to 3 `candidates` | `protocol.py:47-53`, `:62` |
| candidate | motion (`move_to_pose`, `move_relative`, `approach`; `xyz_m`; nullable quaternion; `transit` or `contact`), or `open`/`close`, or `wait` with 1 to 120 steps | `protocol.py:39-46` |
| `measurements` | 0 to 8; `id`, `kind` (`segment`/`point`/`surface`), `query`, `view` (`external`/`wrist`), `region`, `pixel` | `protocol.py:54-57`, `:63` |

`validate_contract` (`protocol.py:102-171`) checks cross-field rules before any prefix can execute: only `execute` has segments (`:108-109`), only `measure` has measurements (`:110-111`), the map may change only on `execute` (`:112-113`), alternatives must stay in one family (`:135-138`), and measurement geometry is checked against the image (`:139-166`).

The harness, not the model, assigns step budgets: open 16, close 20, wait = model steps, transit 120, contact 80 (`protocol.py:123-131`; told to the model at `client.py:60-61`). Each candidate is then validated by H1's `validate_execution` as a one-segment execution (`protocol.py:133`). H1's `MAX_SEGMENTS = 6` and `MAX_EXECUTION_STEPS = 240` therefore never bind in V3.

A rejected answer becomes a `ProtocolRepairError` (`protocol.py:12-18`, `:168-171`). The executor feeds the rejected draft back once and ends as `blocked` on a second identical failure (`executor.py:154-163`).

**Exercised (H):**

- 259 requests, all accepted, 0 repairs.
- 202 `execute`, 44 `measure`, 13 `finish`, **0 `blocked`**.
- 490 segments in 202 batches: mean 2.43 per batch, largest 6 (limit 24).
- **All 490 segments had exactly one candidate.** The 1-to-3 alternatives mechanism was never used.
- Checkpoints: 101 `observe`, 40 `held`, 63 `released`, 286 none.

### 1.3 Execution path

- **Resolution.** `move_relative` and `approach` are converted to absolute targets from the measured segment-entry state; a null quaternion keeps the entry orientation (`executor.py:195-203`).
- **`RoutedFragment`** (`executor.py:58-76`) subclasses H1's `FragmentSequencePrimitive` with one segment and the current map snapshot (`:61-62`). It swaps in `HoldingActionAdapter(max_rotation_rad=.1)` (`:63`; class at `SH/contact_skills.py:180-192`) and adds `commit_action` (`:66-73`) so the guard's returned action is what the primitive later expects as feedback.
  - The adapter swap changes nothing in practice. H1's `Primitive.next_action` already applies the same 1 nrad orientation refresh (`SH/contact_skills.py:195-204`, `:358-366`). Measured: 339 of 339 first actions identical, 7 of 7 done at entry in both.
- **Where `TransitRoute` is built.** In `FragmentSequencePrimitive._enter_segment`, only when `profile == "transit"` and the skill is a motion (`SH/agent_speedup_v2_user_check_fragments.py:293-308`). In V3 that means inside `RoutedFragment.__init__`, called from `_activate` (`executor.py:214`), so route construction is charged to `decision` time. Per-step tracking (`_prepare_route`, `fragments.py:323-331`, `:366-367`) runs inside `observe_transition`, so it is charged to `feedback` time.
- **Contact-profile motion and gripper stages are never routed**: with no route, the command is simply target minus position, capped at 5 mm (`fragments.py:339-344`).
- **When `TransitRoute` refuses** (`SH/agent_speedup_v2_user_check_routing.py`):

| Reason | Condition | Lines | Seen in 15 runs (H) |
|---|---|---|---:|
| `route_exceeds_local_map` | local cube half-width over 0.5 m | `:74-75` | 0 |
| `route_start_blocked` | `field.query(start) is None` | `:105-106` | 7 |
| `route_goal_blocked` | `field.query(goal) is None` | `:107-108` | 0 |
| planner failure / `route_planner_no_progress` / `route_length_limit` | A* search fails | `:134-143` | 0 |
| `route_goal_connector_blocked` | last connector invalid | `:147-148` | 0 |
| `invalid_measured_start` (tracking) | measured position fails `field.query`, or leaves the local cube | `SH/tracking.py:83-84`, routing `:183-184` | 3 |
| `no_valid_reference` (tracking) | no valid look-ahead chord | `SH/tracking.py:142`, routing `:169-170`, `:183-184` | 0 |

- `field.query` is `FineCompactField.query` (`SH/fine_distance_planner.py:117-130`). It returns None when the point, **or any of the up to eight corners of its lattice cell**, lies inside a clearance-inflated box (`:122-128`; same rule in `_point_valid`, `:101-106`). Inflation is box plus `clearance_m` per axis (routing `:80-81`).
- **After a refusal.** At stage entry the candidate fails with no action issued, so the next candidate would be tried (`executor.py:223-235`); since no segment ever had a second candidate, all 7 went to the model. A refusal while tracking always hands off to the model.

### 1.4 RobotGuard

`V3/robot_guard.py`, called on every fragment action (`executor.py:289-296`).

**What it checks**

- Action finite and within the normalised range; joint feedback present (`:52-59`).
- Joint limits and self-collision of the **current** configuration (`:60-63`, `_check` at `:28-43`). Self-collision is GJK on convex hulls of the Panda collision meshes, skipping pairs whose joint groups differ by at most one (`SH/foundation_harness/robot_geometry.py:127-148`, `:294-304`).
- The same two checks at 0.5 and 1.0 of a **one-step predicted** joint change (`:79-83`). The prediction is a first-order Cartesian velocity model, `v = .711 v + .0732 a·scale/.05` for translation and `.90`, `.027` for rotation (`:72-73`), mapped to joints by damped least squares with damping `.008` (`:74-76`); fingers move at most 3 mm per step (`:77-78`).
- It returns `execute` or `blocked` only (`:85`, `:92-95`). The executor accepts a `scaled` status (`executor.py:297`) that the guard never produces.

**What it never checks**

- Any environment geometry. The evidence field says `external_geometry_checked: False` (`:49-50`). It never reads the obstacle map; the `segment` argument is unused (`:45`).
- The held object.
- More than one control interval ahead.
- Hold actions (`executor.py:261-263` bypasses it) and the evaluator's ten hold steps (`runner.py:266-273`).
- Adjacent links, and finger against finger (same group).

**Exercised:** 10,342 calls, **0 rejections**, 3 shape checks per call, 0 cache hits, 20 to 25 ms per call (10.3 to 25.3 s per run), largest one-step joint prediction error 0.014 to 0.030 rad (`result.json#/agent_stats/robot_guard`).

### 1.5 The measure tool

`V3/vision_tools.py`, `OnDemandVisionTools`.

- **Request types** (`:168-202`, mirrored at `protocol.py:144-152`):
  - `segment`: text query required; returns SAM masks.
  - `point`: explicit pixel required; a text query is optional.
  - `surface`: at least one of query, region or pixel.
- **Backends**, loaded only on the first request that needs them (`:99-123`): `Sam31Segmenter` (SAM 3.1) for any text query (`:113-115`) and `DA3DepthEstimator` (DA3-LARGE-1.1) for `point` and `surface` (`:119-121`). In-process, synchronous, on the control thread.
- **What a `point` returns** (`:360-399`): the world point on the selected pixel's ray at the DA3 depth (`:394-399`), the depth range of a 5 x 5 patch, a local plane normal, and a cross-view check against the other camera's DA3 depth (`:265-312`: `surface_agreement`, `front_conflict`, `occluded`). Status is always `uncertain`, with `verified: False` (`:382-386`).
- **What a `surface` returns** (`:400-404`): visible world bounds of the masked or boxed pixels. **A `segment` returns** mask boxes, areas and uncalibrated scores (`:354-355`).
- **How it reaches the model.** The executor appends the result and asks the model again (`executor.py:177-188`). The context carries the last two tool results (`executor.py:125`), filtered to drop heavy keys and keep at most three mask candidates (`client.py:103-122`). The harness never uses a measurement itself: `action_gate: False`, `coordinate_overrides: False` (`:64-66`).
- **Max age.** Default 60 s (`:21`, launcher `:48`). The clock starts when `act` receives the observation (`executor.py:271`, `:179-180`), so age is the model's latency for the measure request plus the tool time. It is checked before inference (`:481-484`) and again at serving (`:408-418`); expired results are replaced by `observation_expired`.
  - The simulated world does not advance while the model thinks (the simulator is stepped only at `runner.py:207`), so in these runs the age is pure wall time, unrelated to scene change.

**Exercised (H):**

| Quantity | Value |
|---|---:|
| measure calls / measurement requests | 44 / 118 |
| by kind: point / surface / segment | 82 / 24 / 12 |
| with a text query (SAM) / depth only | 22 / 96 |
| view: external / wrist | 101 / 17 |
| SAM backend calls / DA3 backend calls | 8 / 43 |
| unavailable / expired / backend errors | 1 / 0 / 0 |
| cross-view on the 82 points: consistent / conflicting / single view | 26 / 21 / 35 |
| tool time, total | 243.1 s |
| of which in the 17 calls that loaded weights | 235.1 s |
| warm call time (27 calls) | 0.2 to 0.7 s |
| largest age served | 58.9 s (t08_002; limit 60 s) |
| follow-up model calls caused / their latency | 44 / 1,121.8 s |

### 1.6 Termination and the release guard

- `finish` and `blocked` set the policy terminal (`executor.py:174-176`); the runner breaks without dispatching another action (`runner.py:190-195`). Other endings are the operator stop file and errors (`runner.py:243-248`).
- **There is no code guard on release.** Nothing stops a `finish` with a closed gripper. The "guard" is three things:
  1. the instruction "finish requires visible task relations and required release; no outside system will place or release for you" (`client.py:46-47`);
  2. a hold that repeats the policy's last gripper command for 10 steps, pose-anchored (`runner.py:260-279`), so the evaluator never releases for the policy (H1 instead ran a release-and-settle counterfactual: `result_summary.json#/physical_audit/diagnostic_settle` of the H1 run);
  3. the strict check, which includes `not_held`.
- All 13 finish claims were made with the gripper open (trace rows `evaluator_same_gripper_hold`, `gripper_command`). A finish while holding was not exercised.
- No caps: t08_002 ran 1,041 s, 1,278 actions and 28 calls until the user stopped it.

### 1.7 Scoring

- Raw LIBERO success: `sim.status` (`runner.py:42-43`), read at the finish instant (`:256`).
- Truth is requested from the simulator worker at the finish instant and after the hold (`:259`, `:278`). Each atom carries six strict checks: `at_rest`, `com_over_target_footprint`, `not_held`, `orientation_kept`, `supported_by_target`, `supported_only_by_target` (`trial/truth_terminal.json#/atoms/*/checks`). Raw `on` is origin within 30 mm of the target centre in xy plus contact (`#/atoms/*/libero/tested`).
- **Combination rule** (`runner.py:319-324`):

  `strict_success = status == "finish" and raw_at_terminal and strict_terminal and raw_hold and strict_hold`

- Consequence: t04_001 and t08_001 score false although raw and strict both hold after the hold. Their only failing check at the finish instant is `at_rest` on the last-released object (`truth_terminal.json#/atoms/1/checks/at_rest` for t04_001; `#/atoms/0/checks/at_rest` for t08_001). The plan's UD-05 scores "after a 10-step hold settle, also reporting the finish instant" (`PLAN:621`).
- `completion_wall_s` is reported only when `strict_success` is true and includes the hold (`runner.py:338`).
- The contact record is written before the hold (`runner.py:258`), so contacts during the hold are not saved.

### 1.8 Timing accounting

- `online_wall_s` runs from just before the first decision to just after the terminal event (`runner.py:156`, `:252-253`, `:325`). It includes model waits, tool waits, simulator steps, logging and video submission. Nothing is subtracted (`video_time_subtracted: False`).
- Named timers (`runner.py:90`): `decision` (model + perception + guard + route construction), `failed_decision`, `simulator_step`, `feedback` (includes route tracking), `recording_submit`, `trace_write`, `status_write`. Unaccounted online time is 0.24 to 0.84 s per run (`result.json#/performance/other_online_wall_s`).
- Policy-side sums: `model_s`, `vision_tool_s`, `robot_guard_s` (`executor.py:149-171`, `:178-181`, `:290-296`).
- Per-request stream timing sits beside each request as `*.stream.json` (`client.py:217-232`).

Measured over 15 runs (10,391 steps; 6,222.0 s online):

| Component | Seconds | Share |
|---|---:|---:|
| model requests | 4,414.9 | 71.0 % |
| simulator step IPC (render and PNG included) | 1,222.7 | 19.7 % |
| vision tool | 243.2 | 3.9 % |
| RobotGuard | 220.6 | 3.5 % |

- Median wall time of a non-model step: **0.126 to 0.172 s** per run. Of that, the simulator step is 0.100 to 0.143 s and the harness side (decision + feedback + video submit) 0.025 to 0.029 s, of which the guard is 0.020 to 0.025 s. No drift across the episode (first-third and last-third medians within 9 ms).
- On the plan's I-19 definition (steps x 0.05 s + blocking waits + compute beyond the control period, `PLAN:205`), finished T04 runs take 185.4 to 474.0 s: r1 185.4 / 261.7 / 228.6; r2 325.0 / 291.6; r3 305.1 / 265.0 / 420.5; r4 474.0. This is my derivation; V3 does not report it.

### 1.9 History and context bounds

- **Model-side history**: a rolling window of the last 6 accepted answers, each reduced to a one-line JSON summary (`client.py:28`, `:147`, `:242-249`). No earlier images are sent (`client.py:167-168`, `:250`); the request carries only the current external and wrist image at detail `high` (`client.py:291-296`).
- **Executor-side context** (`executor.py:124-145`): the last 6 segment outcomes (`:25`, `:134`), the whole remaining queue, the latest feedback, the map snapshot, the last 2 tool results (`:125`), capabilities, and elapsed wall, model and tool seconds.
- **Hard size limit**: 32,000 characters of JSON (`client.py:288-289`). Exceeding it raises `ValueError`, which `_ask` does not catch (`executor.py:154`), so the episode would end as `error`. Largest observed request text: 26,060 characters (t04_002). Each measurement costs roughly 1.2 k characters and up to 2 x 8 can be in context. That failure is latent, not observed.
- **Wire size**: 3,505 to 11,297 input tokens per request; 86,375 to 230,429 per run; 2,138,156 over 15 runs; **0 cached tokens**. H1's T04 reference grew from 7,945 to 87,425 input tokens per call (641,669 over 13 execution calls, 12 images in the last request).
- **Transport**: one HTTP/SSE attempt per request with no retry (`SH/agent_speedup_v2_user_check_transport.py:406-407`; `SH/hybrid_subscription.py:471-489`). V3's `predict` calls `ChatGPTPlanHybridClient.predict` directly (`client.py:240`), bypassing the retry loop of `AgentSpeedUpV2Client.predict`. Any transport failure ends the episode as `error`. Observed failures: 0 of 259. Latency: median 13.8 s, mean 17.0 s, maximum 78.6 s; socket timeout 180 s.

---

## 2. Exact diffs between revisions

Each revision's runs carry byte-identical frozen trees (370 files; within-revision differences: 0; every `source_manifest.json` matches its `source_at_launch`, 0 mismatches). r4 equals the live tree (the live tree only has two extra files, `agent_speedup_v3.html` and `claude_cli_transport.py`).

| Step | Files | Lines | When (UTC) |
|---|---:|---:|---|
| r1 to r2 | 2 | +20 -2 | test 11-10 04:28; first run 04:31 (after 3 r1 runs) |
| r2 to r3 | 5 | +17 -10 | test 05:33; first run 05:41 (after 1 r2 run) |
| r3 to r4 | 6 | +31 -17 | test 06:24; first run 06:28 (after 1 r3 run) |

### 2.1 r1 to r2: obstacle-map instructions only

- `V3/__init__.py` (+1 -1): `REVISION = "astra_tools_r1"` becomes `"astra_tools_r2_obstacle_map"`.
- `V3/client.py` (+19 -1, 300 to 318 lines), inside `INSTRUCTIONS` after line 75. The removed line:

```
-Empty avoid_boxes clears it. These are your estimates, not measured occupancy.
```

The added lines:

```
+Empty avoid_boxes explicitly clears it. On the first execute decision, supply
+coarse relevant stationary obstacles from CURRENT RGB and calibration in the SAME
+response as your actions. context.obstacle_map.source=uninitialized is not evidence
+of free space. Use an empty set only when no relevant obstacles are visible for
+the upcoming transits. Keep relevant boxes even when your selected segment appears
+to clear them; the router decides whether it needs a detour. Reuse an unchanged
+map with null; do not clear it merely to bypass a blocked route.
+
+Before a grasp/carry sequence, replace the map to remove the object you will
+manipulate from the avoid set, retaining other relevant obstacles. Account for
+hand/carried-object extent and estimation error in clearance_m. After moving or
+placing an object, switching targets, or observing changed/incorrect geometry,
+reassess the map in your next normal execute response; include newly placed
+objects when relevant. These are dated estimates, not measured occupancy or
+automatically tracked geometry. The map is fixed for this entire batch: choose
+a map valid for its actions. When later actions depend on observing a changed
+scene, use a visual checkpoint at that boundary and update with the next batch.
+No separate map-only model request or vision-tool call is required.
+
```

- **Meant to change**: make the model write and maintain boxes. In r1 the first `execute` supplied 0 boxes in 5 of 6 runs (1 box in t08_004), and the map was replaced only 1 or 2 times per run.
- **Did it (H)**: yes. In all 9 r2-to-r4 runs the first `execute` carried 3 or 4 boxes at 25 mm clearance; the map was replaced 10 to 17 times per run and clearance grew to 35 to 60 mm.
- **What came with it (H)**: all 10 router refusals occur in r2 to r4 (0 in the 6 r1 runs). Contact-profile actions on T04 rose from 180 / 317 / 218 (r1) to 507 / 481 (r2), 397 / 307 / 583 (r3), 452 (r4). After every refusal the model's next answer was a short contact-profile vertical lift or withdrawal, which the router does not check.
- **Kind**: prompt text. It adds no mechanism, and it deepens reliance on the model-written boxes that the plan removes (`PLAN:38`). The wording itself is task-neutral.

### 2.2 r2 to r3: router grid 20 mm to 5 mm

- `V3/__init__.py` (+2 -1): `REVISION = "astra_tools_r3_grid5mm"`, new `TRANSIT_GRID_SPACING_M = .005`.
- `V3/executor.py` (+3 -2): imports the constant and passes it on:

```
-                         keep_gripper=gripper, obstacle_map=obstacle_map)
+                         keep_gripper=gripper, obstacle_map=obstacle_map,
+                         route_grid_spacing_m=TRANSIT_GRID_SPACING_M)
```

- **Shared** `agent_speedup_v2_user_check_fragments.py` (+6 -3): imports `GRID_SPACING_M`; new keyword on the primitive, stored and forwarded:

```
-    def __init__(self, view: StepView, execution, keep_gripper="open", *, obstacle_map=None):
+    def __init__(self, view: StepView, execution, keep_gripper="open", *, obstacle_map=None,
+                 route_grid_spacing_m=GRID_SPACING_M):
...
+        self.route_grid_spacing_m = route_grid_spacing_m
...
-                    position_tolerance_m=profile["position_tolerance_m"])
+                    position_tolerance_m=profile["position_tolerance_m"],
+                    grid_spacing_m=self.route_grid_spacing_m)
```

- **Shared** `agent_speedup_v2_user_check_routing.py` (+4 -3):

```
-                 max_command_m, position_tolerance_m):
+                 max_command_m, position_tolerance_m, grid_spacing_m=GRID_SPACING_M):
...
+        spacing = GridSpec(size=2, spacing_m=grid_spacing_m).spacing_m
...
-                                + DETOUR_MARGIN_M) / GRID_SPACING_M)
-        grid = GridSpec(size=2 * half_cells + 1, spacing_m=GRID_SPACING_M)
+                                + DETOUR_MARGIN_M) / spacing)
+        grid = GridSpec(size=2 * half_cells + 1, spacing_m=spacing)
```

- Launcher (+2 -1): records `transit_grid_spacing_m` in `configuration.json`.
- **Meant to change**: remove the two `invalid_measured_start` handoffs of t04_002 (steps 276 and 369), where the measured point was 9.9 and 18.5 mm outside the inflated box but a corner of its 20 mm cell was inside. Codex's regression test replays exactly those two positions.
- **Did it**: partly. The first r3 run produced the same class of refusal at step 270: point 4.06 mm outside the box, grid 5 mm.
- **Kind**: parameter tuning against two recorded positions. The validity rule is unchanged.

### 2.3 r3 to r4: 1 mm grid and no transit step budget

- `V3/__init__.py` (+3 -2): `REVISION = "astra_tools_r4_grid1mm_uncapped_transit"`, `TRANSIT_GRID_SPACING_M = .001`, `TRANSIT_MAX_STEPS = None`.
- `V3/client.py` (+4 -2), in `INSTRUCTIONS`:

```
-wait contains skill and steps (1-120). The harness supplies primitive budgets:
-transit120, contact80, open16, close20. Alternatives cannot mix motion, gripper
+wait contains skill and steps (1-120). Transit motion has no action-count budget;
+it continues until measured arrival or execution feedback such as a stall or
+blocked route. Other primitive budgets are contact80, open16, close20.
+Alternatives cannot mix motion, gripper
```

- `V3/executor.py` (+1 -1): `route_grid_spacing_m=TRANSIT_GRID_SPACING_M, allow_uncapped_transit=True`.
- `V3/protocol.py` (+4 -2):

```
-                                 "max_steps": 120 if compact["profile"] == "transit" else 80}
+                                 "max_steps": TRANSIT_MAX_STEPS if compact["profile"] == "transit" else 80}
...
-                normalized = validate_execution({"segments": [candidate]})["segments"][0]
+                normalized = validate_execution({"segments": [candidate]},
+                                                allow_uncapped_transit=True)["segments"][0]
```

- **Shared** `agent_speedup_v2_user_check_fragments.py` (+16 -9): `validate_execution(value, *, allow_uncapped_transit=False)` accepts `max_steps is None` only for transit motion when the flag is set; the total-budget check is skipped when any budget is None; the primitive gains `allow_uncapped_transit=False`, `budget_steps` and `execution_step_limit`, and the two budget tests become conditional:

```
-        elif record["actions"] >= segment["max_steps"]:
+        elif segment["max_steps"] is not None and record["actions"] >= segment["max_steps"]:
...
-        elif self.actions_executed >= MAX_EXECUTION_STEPS:
+        elif self.execution_step_limit is not None and self.actions_executed >= self.execution_step_limit:
```

- Launcher (+3 -1): records `transit_segment_step_cap` and `transit_execution_step_cap`.
- **Meant to change**: (a) the 5 mm refusal of t04_003; (b) a hypothetical slow transit longer than 120 or 240 steps (Codex's test uses a synthetic 0.5 mm-per-step actuator).
- **Did it**: (a) the single r4 run had no cell-rule refusal, but did have a `route_start_blocked` with the start 5.1 mm inside a 55 mm clearance margin. (b) Never exercised: the longest transit in r4 was 35 actions. No transit segment exhausted its budget in any of the 15 runs; the longest was 115 actions (t08_003, r3) and ended as a stall.
- **Kind**: (a) parameter tuning; (b) removal of a threshold, in line with the user's rule and with UD-18 (`PLAN:664`), but with no observed trigger. The stall predicate remains the only bound on transit.

### 2.4 What the grid change does on the recorded data

I replayed every recorded transit stage through the frozen r4 `TransitRoute` at 20, 5 and 1 mm. Inputs were the recorded measured start, the model's target, the map in force, and the recorded per-step measured positions. At each run's own grid the replay reproduces the recorded outcome in **188 of 188 stages**, including the failing step index. All recorded routes are straight, so the commanded motion does not depend on the grid and the replay is exact up to the first refusal.

| Grid | OK | Refused at entry | Refused while tracking | Refusals, point inside the inflated box | Refusals from the cell rule only |
|---|---:|---:|---:|---:|---:|
| 20 mm (H1, r1, r2) | 175 | 9 | 4 | 6 | 7 |
| 5 mm (r3) | 180 | 7 | 1 | 6 | 2 |
| 1 mm (r4) | 182 | 6 | 0 | 6 | 0 |

- The six that survive every grid are starts inside the model's own clearance margin by 1.6, 2.5, 3.7, 4.8, 5.1 and 9.4 mm; none is inside an uninflated box. In five of the six the gripper had just closed on an object or was beside one (H: commanded gripper state and segment object in the event log).
- An exact point-to-box distance test gives the 1 mm result (6) with no grid at all. Removing the 6 needs the plan's checked escape (EXC-B2, `PLAN:244-248`).
- Cost of the finer grid, live runs (E-side wall clock in `trial/trace.jsonl`):

| | r2 (20 mm) | r3 (5 mm) | r4 (1 mm) |
|---|---:|---:|---:|
| route construction per run, total | 0.10 to 0.12 s | 0.25 to 0.34 s | 1.15 s |
| slowest single construction | 0.021 to 0.033 s | 0.052 to 0.101 s | 0.431 s |
| tracking per transit step, median | 3.1 to 3.7 ms | 2.6 to 5.0 ms | 7.5 ms |
| tracking per transit step, 95th percentile | 7.7 to 8.0 ms | 12.2 to 21.8 ms | 80.9 ms |
| tracking per transit step, maximum | 9.8 to 10.5 ms | 18.6 to 23.8 ms | 92.3 ms |
| tracking per run, total | 0.58 to 0.81 s | 1.05 to 1.70 s | 4.22 s |
| non-model steps whose harness compute exceeded 50 ms | 1 to 3 | 2 to 3 | 50 |

- Codex's reports quote only route construction (1.154 s for r4). Tracking adds 4.22 s in that run. In wall time that is small against 558 s; against a 50 ms control period it is not, and the plan's body-planner budget is 3 ms per step (`PLAN:432`).

### 2.5 Shared modules against H1's frozen copies

| File | H1 package (`3cc84ac`) = r1 = r2 | r3 | r4 = live |
|---|---|---|---|
| `agent_speedup_v2_user_check_fragments.py` | `e0815511ee3fe4a0…` | `8daa1ccba8027f14…` | `c31afeb01d28cfb1…` |
| `agent_speedup_v2_user_check_routing.py` | `41f4eb8689ee0ea2…` | `ed5401bdf7fbfdb0…` | `ed5401bdf7fbfdb0…` |
| `fine_distance_planner.py` | `3f97d6aad048f8a3…` | same | same |
| `agent_speedup_v2_client.py` | `33bd1ef20d1dc46c…` | same | same |
| `contact_skills.py` | `48b4dda3762a098c…` | same | same |
| `action.py` | `c3626dda4a726579…` | same | same |

Full SHA-256 of the two edited files:

- H1 `fragments.py`: `e0815511ee3fe4a02abc2f7d50b959d449d20b68657d65a283e087ba79bc9185`
- live `fragments.py`: `c31afeb01d28cfb19594c2d147b580050590f4d9d58710fc0c01065c67def095`
- H1 `routing.py`: `41f4eb8689ee0ea27ad9848e85b182393bc0c9d1ced7a168a25d118df7c776c0`
- live `routing.py`: `ed5401bdf7fbfdb01ebb1003c8b59aa24bb44f6591d53645461aaf67e401ca93`

Three facts:

- **The H1 package is not where the brief says.** It is at `/workspace/agent_speedup_v2_obstacle_harness_100mm/` (not under `gpt_field`). It is a git repository at `3cc84ace2d8d5dcbf8be2c28dd94f90e4ffdc235` with a clean working tree (0 status lines), and its shared modules hash equal to `HEAD`. **It is unchanged.**
- **The live shared modules no longer match H1's copies** (`fragments.py` and `routing.py` differ).
- **The edits preserve behaviour for H1-style callers.** I ran 380 inputs through the H1 package, r1, r4 and the live tree without V3's keyword arguments: 346 recorded V3 activations with their real entry states and maps, the 25 segments H1's own model wrote in its T04 reference, and 7 edge cases. Validation result, done-at-entry flag, progress record (routing diagnostics included, wall time excluded) and first action were identical in 380 of 380, and all module constants are equal. A null `max_steps` is still rejected on the default path in all four trees.

---

## 3. What V3 inherits unchanged from H1

Each H1 finding was checked in the r1 source. "Exercised" counts are from the 15 runs.

| H1 finding | r1 source | Still true in r1 | r3 / r4 | Exercised (H unless marked) |
|---|---|---|---|---|
| Router checks only the grip-site point | `fragments.py:304-308` passes `pose[:3]`; `routing.py:103` scope `model_supplied_boxes_and_grip_site_path`; `fragments.py:182` | yes | unchanged | (E) 3,329 held-object-against-scene samples accrued during one routed transit (t08_003) |
| Router runs only on transit stages | `fragments.py:293`; contact command at `fragments.py:339-344` | yes | unchanged | (E) 82.8 % of forbidden samples (20,816 of 25,144) and 25 of 30 episodes arose in contact-profile, gripper or hold stages |
| Start or goal refused inside an inflated box | `routing.py:80-81`, `:105-108` | yes | unchanged | 6 recorded refusals with the start 1.6 to 9.4 mm inside the margin; 0 goal refusals |
| `invalid_measured_start` while tracking | `tracking.py:83-84`; `routing.py:183-184` | yes | unchanged | 3 recorded (t04_002 x2, t04_003 x1) |
| Hidden 8-corner cell rule | `fine_distance_planner.py:101-106`, `:117-130` | yes, 20 mm cell | **cell shrinks to 5 mm (r3) and 1 mm (r4); rule unchanged** | 4 of the 10 recorded refusals had the point 2.6 to 18.5 mm outside the box |
| Model-written obstacle boxes in metres | `fragments.py:54-59`; `protocol.py:58`; `client.py:74-76` | yes | unchanged (r2 adds prompt text) | 0 boxes in 5 of 6 r1 runs; 3 or 4 in every r2-to-r4 run |
| 1.2 rad transit rotation envelope | `fragments.py:28`, `:288-291` | yes | unchanged | 0 rejections |
| Stall predicate: after 16 actions, under 0.8 mm gain over the last 12 | `fragments.py:43-45`, `:404-419` | yes | unchanged; in r4 it is the only bound on transit | 56 stalls (30 transit, 26 contact); 38 ended within 10 mm of the target |
| Segment and step budgets | `fragments.py:24-26`, `:399-403` | yes, but V3 sets them itself: open 16, close 20, contact 80, transit 120 (`protocol.py:123-131`) | **r4: transit budget None**; others unchanged | 32 budget handoffs: 30 gripper open, 2 gripper close, 0 transit, 0 contact |
| Gripper facts without the palm | `SH/astranomy_agentic_geometry.py:33-47` (grip-site offset, pads, gap; no hand or finger body extent); same hash in H1 | yes | unchanged | sent in every request (`geometry.gripper`); the V3 instructions never mention the palm |
| No contact-aware stop | motion ends only by arrival, stall, budget, gap rise or route refusal (`fragments.py:383-419`); "stall is not a contact certificate" (`:200`) | yes | unchanged | 26 contact-profile stalls |
| Model writes absolute world targets | `protocol.py:39-43`; `client.py:54-56` | yes | unchanged | every motion candidate |
| 100 mm transit and 5 mm contact caps; 4 mm and 2 mm tolerances | `fragments.py:27-34`; launcher `:257` sets the 0.10 m cap | yes | unchanged | `configuration.json#/transit_command_cap_m` = 0.1 in all 15 |

Two inherited properties that the fifteen runs make concrete:

- **The router is a veto, not a planner.** 188 stages produced 0 real detours: 180 direct segments, 7 entry refusals, and one search result that deviated 0.52 mm from the straight chord over 106 mm and then ended in `invalid_measured_start`. H1's T04 reference has `routing.detour_stages = 0` and `planner_search_calls = 0`.
- **Stalls cluster at the end of moves.** Transit stalls end 3.1 to 30.7 mm from the target (median 7.3 mm) after 17 to 27 actions (one after 115). In 22 of the 30 transit stalls the batch still had segments queued, so the stall cost a model call and a re-plan.

---

## 4. Mapping onto the plan

Status: **has** / **partial** / **no** / **different**.

### Layer 1: honest measurement and a fast evaluation loop (M0, M1)

| Plan mechanism | V3 | Evidence | Exercised |
|---|---|---|---|
| Scoring at the policy's own finish; first raw success as a diagnostic | has | `runner.py:165-169`, `:226-229`, `:256-259` | 13 finishes; first raw success 13.9 to 88.3 s before the finish claim where it occurred |
| Scoring instant: after a 10-step hold, finish instant also reported (UD-05) | different | 4-way conjunction, `runner.py:319-324` | 2 of 15 runs flip (t04_001, t08_001) |
| `give_up(reason)` | has, as `blocked` | `protocol.py:60`; `executor.py:174-176` | never used |
| Oracle cues removed | has | no evaluator keys in 259 requests; key blacklist `client.py:31-33`, `:103-107`; the sentence "Simulation pauses during inference" is absent | yes |
| Contact episodes by subclass and phase | no | sample counters only; contacts during the hold are unsaved (`runner.py:258`) | I derived 30 episodes from 25,144 samples |
| Timing schema, policy time (I-19), tokens per second, canary | partial | timers `runner.py:90`, `:328-348`; no policy time, no canary | timers in all runs |
| One simulator | has | one `UserCheckSimProcess` per episode, launcher `:223` | yes |
| FrameRing, lazy observations | no | images decoded lazily on the controller (`contact_skills.py:281-284`), but the worker still renders and PNG-encodes every step | simulator step 0.100 to 0.143 s |
| Per-step overhead, median at most 0.06 s (`PLAN:185`) | no | median 0.126 to 0.172 s per non-model step | all runs |
| Video out of the loop | different | asynchronous in-process recorder with a bounded queue (`V3/recording.py:123-127`); about 1.5 ms per submit | 0 dropped events in the sampled result |
| Transport retries, token refresh | no | one attempt, no retry (`hybrid_subscription.py:471-489`; `client.py:159`) | 0 failures in 259 |
| Caps (1,800 s, 80 calls) with censoring; sweep harness | no | uncapped by design (launcher `:108-109`); one episode per launch | t08_002 ran 1,041 s to a user stop |
| Config loader with sourced values; flag registry | no | constants in code and `__init__.py` | n/a |
| Build digest | partial, good | 370-file `source_at_launch` + `source_manifest.json` + `terminal_source_audit.json` (launcher `:144-175`, `:241-244`) | 15 of 15 unchanged; manifests verified |
| Task as data | partial | CLI `--task`, `--task-bddl-override`, `--initial-state-override`, `--expected-initial-observation-sha256` | 3 scenes |
| Zero-call replay; H1 equivalence proof | no in V3 | my 380-case differential and 188-stage replay show what is cheaply possible | n/a |

### Layer 2: a measured executor (M2)

| Plan mechanism | V3 | Evidence | Exercised |
|---|---|---|---|
| Fitted OSC plant as one source (EXC-0, a = 0.711, b = 0.0732) | partial, misplaced | the same two constants are literals in the guard's one-step prediction (`robot_guard.py:72-73`), copied from `SH/foundation_vision_harness_V1/motion.py:48-49`; the tracker does not use them | prediction error up to 0.030 rad |
| Braking tracker; realised-progress stall; no deadband (EXC-B3) | no | H1 predicate unchanged | 56 stall handoffs, 824.1 s of model time |
| `stop_on: contact` progress guard | no | none | n/a |
| Exact box distances + checked escape (EXC-B2) | no | r3 and r4 shrink the grid instead; the model performs the escape with unrouted contact moves | 10 refusals, 144.4 s of model time |
| Rotation sequencing instead of the 1.2 rad veto (EXC-B1) | no | veto unchanged | 0 triggers |
| Reachability and joint margins (EXC-C5) | partial | guard rejects at joint limits; no planning | 0 rejections |
| Guard response resolved locally (EXC-C1) | partial | next candidate if nothing moved, else hand off (`executor.py:223-235`) | never (no rejections, no second candidates) |
| Grasp-gap predicates (EXC-D1a) | no | "stable gap does not establish holding" (`executor.py:141`); `held` goes to the model as an image review | 40 `held` checkpoints |
| Tool-envelope text (GT8) | no | gripper facts without the palm | n/a |
| Compact context (PC4): current image pair only | has | `client.py:291-296` | later calls at most 11,297 input tokens (H1: 87,425) |
| Compact context: static cacheable prefix, append-only transcript | different | rolling 6-summary window, context rebuilt each call | 0 cached tokens in 2,138,156 |
| `why` dropped (UD-21) | no | required, up to 500 characters | all answers |
| Quaternion in the hemisphere of the first measured orientation | partial | done for `robot_pose_wxyz` only (`client.py:278-282`) | all requests |
| Macro layer removed; verbatim outcome reasons | has | no macros; reason, detail, routing and stall evidence kept (`executor.py:39-55`) | yes |
| Remove `MAX_EXECUTION_STEPS` (UD-18) | partial | never binds in V3; r4 also removes the transit segment budget; contact, open and close budgets remain | 32 budget handoffs remain |

### Layer 3: perception as a resident service (M3)

| Plan mechanism | V3 | Evidence | Exercised |
|---|---|---|---|
| Resident, asynchronous service | no | lazy, in-process, synchronous (`vision_tools.py:99-123`) | 235.1 s of loading in 17 calls |
| Fail-open | has | unavailable results never gate motion (`vision_tools.py:64-66`, `:430`) | 1 unavailable, no effect on control |
| FK-rendered robot mask; measured support plane | no | none | n/a |
| Association by geometry | partial | cross-view depth agreement, reported to the model only (`vision_tools.py:265-312`) | 26 consistent, 21 conflicting, 35 single view |
| Instance inventory; discovery; held-object tracking | no | none | n/a |
| Perception wait counted in policy time | has | tool time is inside `decision` and `online_wall_s` | 243.2 s |

### Layer 4: metric grounding in the harness (M3)

| Plan mechanism | V3 | Evidence | Exercised |
|---|---|---|---|
| Harness object map with IDs and sigma | no | `TransitObstacleMap` holds the model's boxes (`routing.py:25-48`) | n/a |
| Model points, harness measures (`locate`, no extra round trip) | partial, the seed | `point` returns the world point on the chosen pixel's ray (`vision_tools.py:394-399`), but only after an extra model round trip, without sigma, and the model must copy the metres into its next answer | 82 point requests |
| Target references resolved at the moment of use | no | absolute or relative metres from the model | n/a |
| Model-written obstacle boxes removed | no; r2 goes the other way | section 2.1 | 3 or 4 boxes in every r2-to-r4 run |

### Layer 5: body and held-object swept planner, then fewer calls (M4, M5)

| Plan mechanism | V3 | Evidence | Exercised |
|---|---|---|---|
| Body + held-object swept planner used as a planner | no | the guard is a self-only, one-step veto; the point router is a veto in practice | 0 detours, 10 refusals, 0 guard rejections |
| Robot body model from `foundation_harness` | has, as a component | `RobotCollisionModel` (`robot_geometry.py:151-292`) loaded by the guard (`robot_guard.py:21`) | 31,026 shape checks |
| Committed sequences with measured continuation predicates | partial | batches up to 24 with arrival and gap-stable predicates; no grasp predicates; checkpoints wherever the model puts them | 202 batches, mean 2.43 segments |
| Asynchronous verification | no | every checkpoint pauses the queue (`executor.py:333-339`) | 102 checkpoint calls, 1,894.0 s |
| Measured approach speed | no | fixed 5 mm contact cap | n/a |
| Plan-call fold (deferred in the plan) | has, by construction | single request kind | 15 first requests, median 8.2 s |

---

## 5. Rules check

### 5.1 Task or benchmark nouns and evaluator leakage

- **Instructions on the wire**: three variants. r1: 4,508 characters; r2 = r3: 5,755; r4: 5,866. Greps for 43 object, fixture and benchmark nouns find only the modal verb "can" (twice). The only evaluator-like words are "task success" and "collision freedom", both in disclaimers.
- **Schema on the wire**: one variant for all four revisions (3,121 characters); vocabulary is generic.
- **V3 package code and the launcher**: no task nouns. The one hit is the word `bddl` inside the private-key blacklist (`client.py:32`).
- **Request text of all 259 requests**: none of the 15 blacklisted evaluator keys occurs. The model-facing context keys are fixed (`client.py:29-30`).
- Two things do reach the model in every request:
  - simulator provenance strings in the inherited camera and gripper metadata (`simulation_world`, `mujoco_name: agentview`, `raw_mujoco_rgb_vertical_flip_no_crop`, `PandaGripper`, an asset path);
  - the absolute local paths of the SAM and DA3 weights (`context.capabilities.vision.sam_checkpoint`, `.da3_model`; `vision_tools.py:59`).

  Neither is evaluator data. Both are unnecessary in a prompt.

### 5.2 CLI flags per revision

From `authorization.json#/argv` of each run.

| Flag | Used by | Per-task? |
|---|---|---|
| `run --approved`, `--output` | all 15 | no |
| `--task` (`libero_10_t4`, `_t8`, `_t7`), `--episode-index 0` | all 15 | task identity (data) |
| `--task-bddl-override`, `--initial-state-override`, `--expected-initial-observation-sha256` | the 14 obstacle runs; absent in t07_001 | scene definition (data). Hashes are equal across all T04 runs and across all T08 runs |
| `--vision on-demand` | all 15 | no |
| `--store-dir` | all 15 | no |
| `--sam-checkpoint`, `--da3-model` | the 9 runs launched from a frozen tree (t04_005 to _009, t08_002 to _005) | no; they repair the default weight path, which is relative to the launch root |

- No flag sets a threshold, prompt or query per task. The 100 mm transit cap is a launcher default (`:257`), not a flag.
- Launch roots (`argv[0]`): six runs from the live tree; t04_005, t04_007, t08_002 and t08_003 from `t04_003/source_at_launch`; t04_006 from `t04_001/source_at_launch`; the two matched pairs from `output/r1_two_task_20261111_001/runtime` and `output/r2_two_task_20261111_001/runtime`.

### 5.3 Numeric parameters V3 adds on top of H1

"Source" is what the code or the design document gives.

| Parameter | Value | Where | Documented source |
|---|---|---|---|
| Gripper open / close step budgets | 16 / 20 | `protocol.py:125` | none. **Wrong for open**: 30 of 30 openings from a gap of 42 mm or less ended `segment_budget_exhausted`, with the 5-sample gap range still 1.57 to 1.99 mm against the 0.6 mm criterion |
| Transit / contact step budgets | 120 / 80 (r4: None / 80) | `protocol.py:131` | none (H1's model chose 60 to 100 and 35 to 90 itself) |
| Segments per batch / candidates per segment | 24 / 3 | `protocol.py:52-53`, `:62` | none; largest batch seen 6, candidates always 1 |
| Measurements per request | 8 | `protocol.py:63` | none |
| `why` length; history summary `why` length | 500; 240 | `protocol.py:61`; `client.py:243` | none |
| History window / segment outcomes / tool results in context | 6 / 6 / 2 | `client.py:28`; `executor.py:25`, `:125` | none |
| Context size limit | 32,000 characters | `client.py:288` | none |
| Mask candidates kept; array elision | 3; over 64 elements | `client.py:112-118` | none |
| Vision max age | 60 s | `vision_tools.py:21`; launcher `:48` | none |
| Point patch / surface patch | 5 x 5 px / 7 x 7 px | `vision_tools.py:366`, `:242` | none |
| Plane-fit flatness / minimum points / sample cap | 0.2 / 6 / 2,048 | `vision_tools.py:317-324`, `:381` | none |
| Guard plant, translation | 0.711, 0.0732 | `robot_guard.py:72` | comment "already used by V2"; equal to the plan's measured EXC-0 values (`PLAN:237`) |
| Guard plant, rotation | 0.90, 0.027 | `robot_guard.py:73` | same comment only |
| Guard damping / finger rate / samples / cache size | 0.008 / 3 mm per step / 0.5 and 1.0 / 24 | `robot_guard.py:75`, `:78`, `:79`, `:41` | none |
| Evaluator hold | 10 steps | `runner.py:267` | matches UD-05 |
| Router grid | 5 mm (r3), 1 mm (r4) | `__init__.py` [r3], [r4] | regression test on two recorded positions |
| Transit step cap | None (r4) | `__init__.py` [r4] | synthetic test |
| Reasoning effort; image detail | high; high | `client.py:138-143`, `:200`; `SH/agent_speedup_v2_client.py:800` | user rule (effort) |

None of these would pass the plan's rule that every number has a recorded source (`PLAN:87-88`).

### 5.4 Subscription only

- All 15 `result.json` files: `#/client_stats/budget_snapshot/api_key_calls = 0`, `billing = "chatgpt_subscription"`, `api_calls = subscription_inference_calls` (259 in total), `unknown_usage_calls = 0`. All 259 request logs say `billing: chatgpt_subscription`, `api_key_fallback: false`, `automatic_request_retry: false`, model `gpt-6-astra`, effort `high`.
- **Caveat**: `api_key_calls` is a hard-coded `0` in `budget_snapshot` (`SH/chatgpt_plan.py:445`), and the two log labels are constants (`client.py:173-174`). They cannot be non-zero. The structural evidence is the code path: the client is built with `api_key=""` (`SH/chatgpt_plan.py:421`), prices are refused (`:417-418`), and the bearer token comes from `SubscriptionCredentials` (launcher `:209-213`). The token itself is redacted in the logs, so its kind is **UNVERIFIED**.

### 5.5 Against the user's standing rules

| Rule | V3 |
|---|---|
| One frozen general framework; no per-task code, prompts, thresholds or inputs | holds for code, prompt and flags. But the build was not frozen: four revisions in 9.5 hours, each of r2 to r4 written after a single run of its predecessor |
| Prefer removing vetoes over adding thresholds | mixed. Removed: the oracle stop and the transit budget (r4). Kept: start refusal, cell rule, rotation envelope, stall. Added: RobotGuard (a veto that never fired), fixed open and close budgets, the 60 s age limit, the 32,000-character limit |
| Derive parameters from measurement | no. r3 and r4 fit a grid to recorded failures; the open budget contradicts the measured opening time |
| Acceptance by an all-task sweep on one frozen build | no. 3 scenes; 6, 3, 5 and 1 runs on four builds |
| Subscription only | yes (5.4) |

---

## 6. Judgement (labelled; everything above is measurement or code reading)

### 6.1 Which revision is the sound base: r1

1. **r1 is the only revision whose executor and router are byte-identical to H1 at `3cc84ac`.** Everything measured on H1, and the plan's M0 equivalence check, applies to it directly. r3 and r4 put V3-specific parameters into shared files that the plan wants kept identical to H1.
2. **r2 is prompt pressure in the direction the plan abandons.** Its 19 lines make the model keep the boxes that Layer 4 removes. In the nine runs that carry them the router produced 10 refusals and no detour, and 82.8 % of forbidden-contact samples arose in stages the router never sees.
3. **r3 and r4 are tuning of a rule the plan replaces.** The exact-distance test gives r4's result with no grid and no per-step cost. The uncapped transit of r4 matches UD-18 and can be kept as an idea, but it has never been exercised.
4. **Outcomes do not argue for the later revisions.** This is not a causal claim: there are 1 to 3 runs per cell and the model's own choices dominate.

| Task | Rev | Runs | Online s (mean) | Actions (mean) | Calls (mean) | Raw and strict after hold |
|---|---|---:|---:|---:|---:|---|
| T04 | r1 | 3 | 281.0 | 498.7 | 16.3 | 2 of 3 |
| T04 | r2 | 2 | 386.1 | 728.5 | 17.5 | 1 of 2 |
| T04 | r3 | 3 | 403.2 | 680.7 | 16.3 | 1 of 3 |
| T04 | r4 | 1 | 558.0 | 757 | 21 | 1 of 1 |
| T08 | r1 | 2 | 250.4 | 490 | 12.5 | 2 of 2 |
| T08 | r2 | 1 | 449.8 | 936 | 15 | 1 of 1 |
| T08 | r3 | 2 | 765.2 | 1,106.5 | 24 | 0 of 2 (both user-stopped) |

r1 still needs four fixes before it is a base. None of them is tuning:

- drop or measure the `open16` / `close20` budgets (30 avoidable calls in 15 runs);
- score per UD-05 and save the contact record after the hold;
- retry transport errors on the same observation;
- do not step the simulator while waiting for a measurement or after a stage-entry refusal.

### 6.2 Adopt as they are

- **The batched one-request protocol**, including full-answer validation before any prefix executes and a single repair re-ask. 259 of 259 answers were accepted. It is the natural carrier for the plan's committed sequences. I would drop the 1-to-3 alternatives: 0 of 490 segments used them.
- **The termination and scoring flow**: never stop on raw success, hold with the unchanged gripper command, truth at the finish instant and after the hold, first raw success as a diagnostic. Only the combination rule should change to UD-05.
- **The source freeze**: `source_at_launch`, manifest, terminal audit. It is what made this analysis and the offline replays possible.
- **The bounded context with the current image pair only**: later calls are at most 11.3 k input tokens against H1's 87 k.
- **The geometry core of `measure`** (pixel, ray, depth, world point, cross-view check, frame binding and provenance fields) as the seed of `locate`.
- **The quaternion hemisphere alignment** and the **private-key guard** on model-facing context.
- **`RobotCollisionModel`** as the robot body model.

### 6.3 Replace

- **Model-written boxes with the point router.** In 16 runs (15 here plus H1's T04 reference) it never planned a detour and refused 11 times.
- **The grid tuning**, by exact distances and the checked escape.
- **The per-step RobotGuard veto**: 20 to 25 ms per step for 0 rejections in 10,342 calls. The same checks belong in stage planning; the plant constants belong in one measured artefact.
- **The measure round trip**, by a resident service and in-answer references. As built, each use costs one model call (median 22.4 s for the follow-up) and the first uses cost 8 to 26 s of loading.
- **The fixed primitive budgets and the H1 stall predicate.**
- **The wall-clock max age**, by event-based validity.

### 6.4 What V3 still lacks relative to M0 to M2

- **M0**: a config loader with sourced parameters and flags; the frame ring (the simulator step is 0.100 to 0.143 s of the 0.126 to 0.172 s per step); a zero-call replay harness and the H1 equivalence proof; task-as-data beyond CLI overrides; post-hoc video.
- **M1**: contact episodes with subclass and phase, including the hold; policy time per I-19; transport retries and token refresh; caps with censoring; a sweep harness with a coverage map; a canary.
- **M2**: the whole measured executor (plant-based braking tracker, realised-progress guard, `stop_on: contact`, rotation sequencing, exact distances with escape, reachability planning, grasp-gap predicates, tool-envelope text) and a cacheable append-only context.

What V3 contributes toward M0 to M2 is therefore the protocol shell, the scoring flow, the freeze and the context bound. **The executor is H1's, with H1's findings intact.** The 98 executor-triggered calls (37.8 % of calls, 28.9 % of model time) measure what M2 is aimed at.

---

## 7. Corrections, unverified items, open questions

### 7.1 Statements this analysis refutes or qualifies

1. **Brief**: the H1 package path `/workspace/gpt_field/agent_speedup_v2_obstacle_harness_100mm/` does not exist. The package is at `/workspace/agent_speedup_v2_obstacle_harness_100mm/` (commit `3cc84ac`, clean).
2. **Brief**: "r2: only change +19 lines in client.py". Exact: `client.py` +19 -1 and the revision string in `__init__.py` (+1 -1).
3. **Brief**: r3 and r4 also changed the launcher (record-only fields). r4 also changed `protocol.py` and four lines of the instructions, so r4's prompt differs from r3's.
4. **Brief**: the scoring rule is a 4-way conjunction. It makes t04_001 and t08_001 failures although raw and strict both pass after the hold.
5. **Codex, `STANDALONE_COMPARISON.md`**: the `HoldingActionAdapter` swap is said to make dispatched actions possibly differ from H1's. Measured: identical in 339 of 339 recorded cases, because H1's `Primitive.next_action` already applies the same refresh.
6. **Codex, r4 report and design document**: "route construction totals 1.154 s" leaves out per-step tracking (4.22 s; 95th percentile 80.9 ms per transit step; 50 steps over the control period).
7. **Codex, design document**: "old source files remain as they were". The live `fragments.py` and `routing.py` were edited. Behaviour on the H1 call path is preserved (380 of 380), and the H1 package itself is untouched.
8. **Codex, r3 note**: 5 mm is described as a targeted mitigation. Quantified on all recorded inputs: 13 to 8 refusals; 1 mm reaches 6, the exact-distance floor.
9. **Brief**: `api_key_calls` is a hard-coded constant; the requested check cannot fail.
10. **Design document**: says a failing first candidate lets the executor try the model's alternates. True in code, never exercised (0 of 490 segments had an alternate).
11. **Confirmed, not corrected**: the H1 reference numbers (549 actions, 14 calls, 287.3 s + 17.5 s) match `result_summary.json#/steps`, `#/model_calls/total`, `#/timing/control_without_video_s`, `#/timing/initial_plan_model_s` of the H1 run. Codex's r2 `COMPARISON_ANALYSIS.md` numbers that I recomputed agree (contact-profile actions 218 to 481 and 188 to 645; start refusals at T04 step 87, T08 steps 25 and 304).

### 7.2 UNVERIFIED

- That the bearer token is an OAuth subscription token (redacted in the logs).
- H1's per-step overhead (0.158 s without video, 0.282 s with), taken from `PLAN:185`.
- Which object pairs make up each forbidden-contact episode (I classified by stage kind and evaluator class only).
- Any causal effect of r2, r3 or r4 on time, calls, success or contacts.
- Contacts during the 10 hold steps (not saved by the runner).
- Videos and images were not viewed.
- Replay timings were taken on a shared machine; the live-run timings in section 2.4 are the ones to rely on.

### 7.3 Open questions

1. Scoring: UD-05 (after the hold, finish instant reported) or V3's conjunction? It changes 2 of 15 results.
2. Should any robot-self check run per step, given 0 rejections in 10,342 calls at 20 to 25 ms each?
3. While model boxes still exist (M0 to M2, `PLAN:234`), should r2's map-maintenance wording be used, or H1's own?
4. What produces the near-target stalls (21 of 30 transit stalls end within 10 mm)? This slice did not separate overshoot, orientation coupling and held-object drag.
5. Is the rise in contact-profile motion after r2 caused by the prompt? It needs matched repeats.
6. Should a measurement request step the simulator at all (UD-42 says pause and account as idle)?

---

## 8. Scripts and results

Scripts are in `/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/scripts/`; results in `.../v2_run003/results/`; figures in `.../v2_run003/figures/`.

| Script | Result | What it produces |
|---|---|---|
| `v3_arch_plan_hashes.py` | `v3_arch_plan_hashes.json` | hashes of the V3 package and shared modules in 15 runs, the live tree, the H1 package and the H1 run; tree diffs; within-revision consistency |
| `v3_arch_plan_runs.py` | `v3_arch_plan_runs.json` | per-run status, scoring flags, calls, timers, guard and vision statistics, argv, configuration |
| `v3_arch_plan_events.py` | `v3_arch_plan_events.json` | per-run protocol use, maps, measurements, segment outcomes, routing |
| `v3_arch_plan_refusals.py` | `v3_arch_plan_refusals.json` | every recorded router refusal with exact box geometry; budget and stall segments |
| `v3_arch_plan_wire.py` | `v3_arch_plan_wire.json` | instructions and schema variants, noun and leak greps, context sizes, tokens |
| `v3_arch_plan_timing.py` | `v3_arch_plan_timing.json` | per-step timing by stage kind; I-19 policy time |
| `v3_arch_plan_route_replay.py` | `v3_arch_plan_route_replay.json` | 188-stage replay at 20, 5 and 1 mm |
| `v3_arch_plan_default_path.py`, `_worker.py` | `v3_arch_plan_default_path.json` | 380-case differential of the shared modules across H1, r1, r4 and live |
| `v3_arch_plan_routedfragment_equiv.py` | `v3_arch_plan_routedfragment_equiv.json` | `RoutedFragment` against `FragmentSequencePrimitive`, first actions |
| `v3_arch_plan_contacts_by_stage.py` | `v3_arch_plan_contacts_by_stage.json` | evaluator forbidden samples by harness stage kind; episodes |
| `v3_arch_plan_figures.py` | two PNG files | the figures above |
| inline snippets, saved as results only | `v3_arch_plan_diffstat.json`, `_handoffs.json`, `_call_triggers.json`, `_gripper_budgets.json`, `_by_revision.json` | diff statistics, handoff classes, call triggers, gripper budgets, per-revision table |
