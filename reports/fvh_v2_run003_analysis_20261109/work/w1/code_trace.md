# code_trace — the code paths that stopped, slowed or terminated V2 run 003

Run: `/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003` (harness `foundation_vision_harness_V2`, revision `evidence_recovery_r3`).
All `file:line` references are into `source_at_launch/src/gpt_field/` of that run directory. Conventions used below:

* `events.jsonl` `step` = `policy.step_index` at decision time (executor.py:222). A `trace.jsonl` action line's `step` is that policy step **+1** (runner.py:211 increments `steps` before the `append("action", …)` at 230). Example: "trace step 31" = policy step 30.
* Online time = `at_s − 1928163.710` (policy `started_at`; `terminal.wall_s` 208.387 at `at_s` 1928372.097).
* `TRANSLATION_SCALE_M` in this run is **0.10 m**, not 0.05 (configuration.json `osc_translation_scale_m: 0.1`; action.py:20-23 `max(0.05, GPT_FIELD_USER_CHECK_TRANSIT_ACTION_M)`). The brief's "0.05 m per unit" is wrong for this run; every number below uses 0.10 and reproduces the logs (51/51 steps).
* PREDICTED vs PHYSICAL: every "blocked/conflict/expired" below is a harness prediction. The evaluator contact monitor recorded `forbidden_contact_points = 0`, `points_robot_scene = 0`, `points_robot_object = 0` over 1587 checks (`trial/terminal_evaluator_status.json`).

Scripts (all read-only on `/workspace/gpt_field`, numpy/scipy only): see §6. Figure: `/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/figures/code_trace_scene_age_timeline.png`.

---

## 1. Summary (5 lines)

1. **Terminal bug confirmed line by line.** `scene_expired` is a freshness condition (motion.py:302-304) but `_recover`/`_handoff` fingerprint it like a geometric blocker: the fingerprint (executor.py:61-135) holds only `{reason, causes, object, contact_region, view, pixel_patch}` plus the local robot state; scene age and frame id are excluded by design (docstring 62-67). The expiries at policy steps 49, 59, 61 (robot moved 0.845 mm / 0.00087 rad / 0.05 mm fingers in between) hashed to one key `42435e…`; the 2nd occurrence skipped the refresh (executor.py:496→516-521) and handed off, the 3rd hit `failed_segments` (484-485) → `blocked`. Codex's REPORT/DEEP_ANALYSIS account is confirmed in every checkable detail, with one correction (§2.9).
2. **Model latency is counted as scene age.** `captured_at_s` is the time of the first `submit()` for an observation object (V1 scene.py:296-304), registered even by a cadence-skipped submit *before* the model call; the forced post-model submit reuses it (302, 325-326). The five bound frames were 30.66 / 13.95 / 21.52 / 19.79 / 30.60 s old at bind = model latency (26.5/8.7/16.4/14.8/25.6 s) + ~4.6 s perception + ~0.4 s. With `unavailable_scene_s = 20` any plan whose request took > ~15 s arrived expired; with `stale_slow_s = 5` and ≥ 4.44 s publish latency **no dispatched step was ever nominal** (51/51 with age > 5 s, min 5.398 s): commands were capped at 5 mm (37 steps at exactly 5.000 mm) → 1.26 mm/step (OSC steady-state gain 0.253 × 5 mm) → 39 steps for the 50 mm move. Independently, 44/51 steps had unresolved points "nearby", which caps at 5 mm regardless of age (motion.py:253-257).
3. **The three geometric vetoes are inflation/tolerance effects.** Step 4: the link5 point was 36.0 mm *outside* the hull but inflated by 41.9 mm (3 mm margin + 7.2 mm joint band + 20 mm single-view position error + 11.7 mm voxel-coarsening radius). Step 46: 6.4 mm (link2) and 10.5 mm (link5) outside. Step 49: `unresolved_swept_region` fired on robot-labelled points that the link approached by 0.13-0.18 mm against a 0.1 mm tolerance (motion.py:199-200). Then the ladder accepted a null `rotation_first` action (0 mm, 0.00015 rad) eight times in a row (trace 52-59) until the scene expired: a livelock the fragment stall detector (16 steps) could not catch in 11 actions.
4. **The step-4 blocker is a robot-silhouette-edge pixel.** Pixel (290,6) lies 1.4 px outside link6's and 13 px outside link5's convex FK silhouette but 39.6 px inside link2's; its DA3 range 0.793 m is robot-plausible (29-51 mm from the link5/6 envelopes) yet the residual was taken against link2 (entry 1.082 m): −0.2886 m → `foreground` (scene.py:228) → "external" via the `~foreground` exclusion (scene.py:234). Codex's −288.57 mm is reproduced exactly from the frozen FK. With a robot mask the identical residual becomes "unresolved" (frame 49 points at −0.34 m are `robot_depth_conflict`), so the identity of robot pixels depends on whether the model drew a robot box, not on geometry.
5. **Grounding, pixel convention and protocol.** The step-1 rejection reproduces exactly (−44.21 mm vs 26.15 mm tolerance; raised at grounding.py:81-82 from the contradiction map built by geometry.py:468-471 with the same test). The PNGs sent to the model are byte-identical to the NPZ rasters and the truth mug origins project inside the model's boxes: no mirror between model pixels and scene geometry. All three protocol-repair classes (runs 001/002/003) are harness-side strictness on fields the schema/instructions allow; two were fixed in r3, the `observe`+object one remains (protocol.py:250-251 vs client.py:92-95). Inventory: 79 numeric parameters gate/scale/veto/terminate motion; only the OSC response fit (a/b) documents a measured source.

---

## 2. Findings

### 2.1 The terminal chain (confidence: high)

Evidence: `code_trace_terminal_chain.py` output; events.jsonl indices 85-111; executor.py.

| online s | policy step | event | code path |
|---:|---:|---|---|
| 156.90 | 48 | `source_binding` frame 47 (age 19.79 s) | `_activate` 454-455 → `_consume_binding(wait=True)` 261-275: `scene = source_scene = frame 47` (270-271) |
| 157.2 | 48 | filter accepts `local_tangent` (age 19.81) | motion.py:342-358 |
| ~157.5 | 49 | first filter call: age ≈ 20.40 s > 20 → `reobserve/scene_expired` | motion.py:302-304 (returns before `_contact_key` 305 and `_assess` 343; `_prepare` 287 had run) |
| 157.5-161.9 | 49 | `_recover`: key `42435e` **new** → `recoveries ∪= {42435e}`, `_refresh(force, wait)` → frame 49 (4.44 s) → `local_reobserve` | executor.py:493-498, 513-515 |
| 162-169 | 49 | two more `local_reobserve` (`local_observation_needed`, new keys), then candidate 0 exhausted → candidate 1 | 516-523 |
| 177.55 | 59 | filter: age 20.048 s → `scene_expired`; `_recover`: `{42435e} ⊆ recoveries` → **no refresh**, `candidate_unavailable`, `candidate_index=2 ≥ 2` → `_handoff` | 496 false → 516-521 |
| 177.55 | 59 | `_handoff`: `{42435e} ∩ failed_segments = ∅` → `failed_segments ∪= {42435e}`, `need_model=True` | 477-491 |
| 182.10 | — | frame 59 (submitted at 177.54 by `_refresh`, cadence due 59−49=10) is published; nobody consumes it | V1 scene.py:321-324 |
| 177.8-203.3 | 60 | model request #6, 25.57 s; `_ask` forces submit of frame 60 with `captured_at_s` = 177.78 (the step-60 act() start) | executor.py:376-379; V1 scene.py:302 |
| 203.5 | 61 | `_refresh`: binding pending → returns without submitting (`latest()` = frame 59, 30.8 s old) | executor.py:244-250 |
| 208.37 | 61 | `_activate` → `_consume_binding(wait=True)` → `scene = source_scene = frame 60`, age 30.60 s | 454-455, 270-271 |
| 208.39 | 61 | filter → `scene_expired` (30.611 s, `filter_wall_s` 0.0115 s) → `_recover`: `{42435e} ⊆ recoveries` → `_handoff` → `{42435e} ∩ failed_segments ≠ ∅` → `_terminal("blocked", "recovery_exhausted_without_changed_evidence")` | 302-304; 516-521; 484-485; runner.py:190-195 withholds the action |

What enters the fingerprint (executor.py:61-135): `visit()` collects `blockers` only from evidence dicts carrying a `part` key or `conflicts` with `joint_limit`/`self:`/`payload_robot:`; the `scene_expired` evidence `{scope, reason, …, scene_age_s, filter_wall_s}` has none, so the fallback blocker `{reason:'scene_expired', causes:['scene_expired'], object:None, contact_region:None, view:None, pixel_patch:None}` (97-103) is used. `same()` (105-123) matches two records when position ≤ 10 mm, rotation angle ≤ 0.1 rad, fingers ≤ 10 mm, joints ≤ 0.05 rad and the blocker dicts are equal after popping `location`/`pixel_patch`. Matches reuse the *first* record's key (128-134), which is why the identical string recurs. Logged states (feedback events): step 49→59: 0.845 mm, 0.00087 rad, 0.050 mm; 59→61: 0.000 mm, 0 rad, 0.008 mm (joints are not logged anywhere; the equal key is the executor's own proof the joint test passed). **Why step 6 did not combine:** its state was 48.1 mm away from the step-49 pose → different key `f9735a…`. `recoveries` and `failed_segments` are cleared only in `reset()` (204): the memory is episode-long, so under this code any later `scene_expired` at a pose within those tolerances of a recorded one skips the refresh (code fact, not a prediction about this run).

Codex check: REPORT "为什么提前结束" items 1-5 CONFIRMED (frame 59 published 182.10 s vs handoff 177.55 s; Codex 182.08/177.53, a 0.02 s clock-origin difference). `_consume_binding` setting both `source_scene` and `scene` CONFIRMED (270-271). "Returned before any geometric check" CONFIRMED for `_contact_key`/`_assess`; `_prepare` (tree build, 287) did run, which is why the call took 11.5 ms. DEEP §1's type-error framing CONFIRMED. One sufficiency correction: at step 61 `latest()` was frame 59 at 30.8 s, also expired, so "navigation scene takes the latest observation" alone (REPORT fix 2) would not have produced a usable scene; a new submit was required (§2.9).

### 2.2 Slow mode and the options ladder (confidence: high)

Evidence: `code_trace_slow_mode.py` (reproduces the logged `scale` for 51/51 steps).

* `age = perf_counter() − scene.captured_at_s` (motion.py:302). If `age > stale_slow_s (5)` or `_response_needs_slow`: `limit = min(1, unknown_command_m / (|a[:3]|·0.10), unknown_rotation_rad / (|a[3:6]|·0.5))` (308-310). For trace step 31: candidate xyz [0.0079, −0.2083, 0.0018] → 20.845 mm → `limit = 0.005/0.020845 = 0.239867` (logged 0.239867) → accepted [0.0019, −0.04996, 0.0004] = **5.000 mm commanded**; measured 1.259 mm.
* Ladder order (313-340): `(limit, label 'nominal' iff limit==1 else 'scaled')`, `limit·0.5 'scaled'`, `limit·0.25 'scaled'`; if both translation and rotation are nonzero: `rotation_first` (xyz=0, rot·limit) then `translation_first`; then `local_tangent ±` (direction rotated 45° in the horizontal plane, magnitude `limit·0.5/√2`); `uncertainty_slowdown` only if `slow < limit·0.25` (never, since `slow == limit` once age > 5). First accepted option is dispatched (342-358).
* Counts: **39 `scaled`** = first-accepted option at `limit` (most), `limit·0.5` (trace 46, 0.0302) or `limit·0.25` (trace 51, 0.0287) after the larger ones failed; **2 `nominal`** (trace 44: candidate 4.55 mm; 45: 0 mm/0.002 rad) — nominal only because the remaining distance was already ≤ 5 mm, not because the scene was fresh; **2 `local_tangent`** (trace 49: three `scaled` options rejected `external_or_robot_constraint`; trace 50: `rotation_first`/`translation_first` rejected `unresolved_swept_region`) — note the accepted direction is 45° off the requested one (trace 49: [0.0177, −0.0177, 0] for a −Y request); **8 `rotation_first`** (trace 52-59): the three scaled translations were rejected `unresolved_swept_region`, `rotation_first` zeroes the translation and scales a 0.0013-rad orientation residual by `limit` → **0 mm, 0.00015 rad** accepted eight times; measured motion 0.001-0.13 mm. The fragment kept proposing the same target, so the loop was closed only by the 20 s expiry; the stall detector needs ≥ 16 actions (fragments.py:43-45), the segment had 11.
* `_response_needs_slow` (381-404): set when the dispatched command's joint prediction misses by > `joint_prediction_limit_rad` (0.10); cleared by the next valid command. It fired **0/51** times.
* Any nominal-speed path with latency > 5 s? **No** for candidates > 5 mm: `limit` binds whenever `|a[:3]|·0.1 > 0.005`. The two "nominal" labels are sub-5-mm candidates. Moreover `unresolved_nearby_slowdown` (253-257) vetoes any accepted option > 5 mm/0.03 rad when any unresolved point is within `radius + 0.02 + 0.015` of a moving body (194): `unknown_nearby_points` was > 0 on **44/51** steps (521-1261), so even a fresh scene would have been capped on those steps. Dispatched command: max 5.000 mm; 37 steps at exactly 5.000 mm; median measured 1.256 mm/step = `b/(1−a)·5 mm = 0.253·5 = 1.266 mm` (V1 motion.py:48-49). The 50 mm segment took 39 steps; first-to-last action feedback 29.2 s.
* Where `captured_at_s` comes from: V1 scene.py:294-304 (`at = old_capture[0] if old_capture else now`; the `_seen` deque registers the observation *before* the cadence check at 317-324) → bridge.py:53,89,94 (`frame_from_step_view(view, geometry, source_id, at)` → `CameraFrame`/`VisionFrame.captured_at_s`) → perception.py:606 (`SceneSnapshot(frame_id, frame.captured_at_s, …)`) → V2 scene.py does not touch it → motion.py:302. **Age is measured from capture (first submit), not from publish.** Minimum publish latency in this run 4.437 s (snapshots.jsonl), so with activation overhead the minimum age at a filter call was 5.398 s. The simulator does not advance during `act()` (runner.py:174 vs 207), the objects never moved (truth `window_disp_mm 0`), and the robot's own geometry is taken from FK at the current joints (motion.py:152-153); the wall-clock age therefore measured nothing physical in this run except the robot's displacement since capture, which state8 gives exactly.

### 2.3 The blocking geometry checks (confidence: high)

Evidence: `code_trace_geometry_margins.py`; events.jsonl indices 19, 75, 88.

Point classes → trees (motion.py `_prepare` 62-103): `scene.scene_points` must be all-`external` (74-76) → `_tree`, with `sigma = point_position_error_m + point_representation_radius_m` (83-87); `evidence.unresolved_points` → `_unknown_tree` with its own radius/error arrays (90-101); `self_points` and `disputed_points` enter **no** tree (only counts in evidence, 273-274). Robot model: `RobotCollisionModel(kinematics)` (V1 motion.py:102) = per-geom convex hulls of the robosuite Panda `robot.xml`/`panda_gripper.xml` collision geoms, grouped by joint index (robot_geometry.py:182-258), posed by `shapes(bound, q, fingers)` (260-292) where `bound = kinematics.bind(state8, q)` places the base so FK reproduces the measured grip pose (robodojo_direct_sim.py:196-206). Prediction (V1 motion.py:382-406): first-order OSC response `v ← a·v + b·Δ/dt` (a=.711, b=.0732) through a damped Jacobian pseudo-inverse for `prediction_steps = 3` steps of 0.05 s; per-joint band = `error·√step + |null-velocity|·dt·0.25·step` (403), lever-armed into `motion_band` by `_part_band` (181-193).

External rule (`_check`, V1 motion.py:229-253): point conflicts when `collision_margin_m(0.003) + motion_band + sigma − phi ≥ 0` (phi = signed distance outside the hull); the overlap logged is that left-hand side. Unresolved rule (`_unknown_check`, V2 motion.py:189-206): `band = radius + 0.002`; "entered" when `end ≤ band and (start > band or end < start − 0.0001)`; bodies moving < 0.2 mm skipped (168); proximity zone `radius + 0.02 + 0.015` (194) feeds the 5 mm cap.

| rejection | option(s) | rule | numbers |
|---|---|---|---|
| policy step 4 (event 19) | `translation_first`, `local_tangent`(2nd) | `external_or_robot_constraint` / `observed_collision_risk`, 4 link5 cells 0.91-5.88 mm | point [−0.1738, 0.0410, 0.8233]: overlap 5.88 = 3.0 + 7.18 (band) + 31.75 (sigma = 20 + 11.75) − **36.04 mm outside the hull**; NPZ frame 4: external, support 1, contradictions 0, source 2839 |
| policy step 4 | `local_tangent`(1st) | `unresolved_swept_region`, link6, `unlabelled_robot_projection`, deepening 0.16 mm | → "ambiguous" → `reobserve/local_observation_needed` (359-362) |
| policy step 46 (event 75) | all three logged | `external_or_robot_constraint`, 11 cells 5.2-29.1 mm, link2 + link5 | link2 point [−0.4965, 0.0758, 0.6946]: 27.16 = 3.0 + 1.55 + 28.97 − **6.35 mm outside**; link5 point [−0.1300, 0.0487, 0.8330]: 29.07 = 3.0 + 7.11 + 29.50 − **10.54 mm outside**; both external, support 1, contradictions 0 → no unresolved reason → `candidate_unavailable/local_candidate_blocked` |
| policy step 49 (event 88) | all three logged | `unresolved_swept_region`, link6/link5/link7, all `robot_depth_conflict`, support 1 | deepening 0.177/0.177/0.135 (link6), 0.130×3 (link5), 0.056/0.083 (link7, "newly entering" since start > band by 0.05 mm); bands 5.8-7.4 mm; ray residuals +0.102..+0.104 (link6), −0.342 (link5), +0.091/+0.096 (link7); `nearby` 1245-1261 |

Representation radius: the final storage voxel was coarsened to 6.25 mm because `max_scene_points = 30000` (V1 scene.py:32, 97) — frame 4 kept 25,255 points for 43,585 external representatives — giving radii up to 16.2 mm (21.5 mm at frame 46) that are added to sigma. The 20 mm `point_position_error_m` is `tolerance_abs_m` applied to every single-view point (V2 scene.py:344-345).

### 2.4 Scene identity classification (confidence: high for the code path; medium for the physical interpretation)

Evidence: `code_trace_geometry_margins.py` (classification sweep + FK re-check), `code_trace_step4_ray_context.py`.

`SceneService._ray_evidence` (V2 scene.py:267-329): for each camera, `semantic` = the point's depth pixel falls in a robot-role mask (280-285); then, with `RobotCollisionModel(include_visual=True)` at the captured joints (288-296), for every convex envelope not containing the camera, the envelope's vertices are projected and their convex hull rasterised (`cv2.fillConvexPoly`, 312-319); points whose pixel lies inside that silhouette get `ray_entry_distances` (robot_geometry.py:60-81), and `residual = range − min entry` (326). `status = "captured_fk_frontmost_ray"` means exactly that: the signed difference between the DA3 range and the frontmost convex envelope that covers the pixel, from FK at capture time; `convex_model_visibility_is_provisional = True` (328) flags that coverage comes from convex body hulls bounded by 98 supporting planes (robot_geometry.py:231-254), not from an occlusion-aware render. `classify_ray_evidence` (210-256): `foreground = residual < −max(error, band)` (228); `uncertain = ~protected & (semantic | |residual| ≤ error+band | (~corroborated & ~foreground))` (233-234) → `unresolved`; `self` only if consistent and (|residual| ≤ 6 mm, or robot-labelled with residual in [−6, +26] mm and not foreground) (239-240); `disputed` for any measurement issue or crossview contradiction (252-255).

Sweep for a single-view unlabelled consistent point (error 0.02, band 0.006): residual < −0.020 → **external**; −0.020..−0.006 → unresolved; |residual| ≤ 0.006 → self; > 0.006 → unresolved; no covering silhouette (nan) → external. With a robot label, −0.2886 single-view → `unresolved robot_depth_conflict`; corroborated → `external corroborated_foreground`.

**Exact condition for the step-4 point:** owner "" (unprotected), `semantic = False` (frame 4 `robot_query_points = 0`: SAM returned nothing for the automatic "robot arm"/"robot gripper" queries, V1 scene.py:331-335 → `robot_not_segmented`; robot masks appear only from frame 5, when the model named a `robot_arm` target with a box), residual −0.2886 (finite, so `projected`), support 1, contradictions 0 → `foreground = True` → `uncertain = False` → `external/observed_external_surface`; no measurement issue (row 6 > 2 px border, 5×5 span 26.28 mm < 34.77 mm tolerance) → not disputed.

Why the residual is −0.2886 m: pixel (290,6) is **outside** the projected convex silhouettes of link6 (by 1.4 px), link7 (6.8 px), link5 (13 px) and inside link2's (39.6 px); the camera ray passes 1.1 mm from link6's envelope (range 0.649 m), 6.0 mm from link7's (0.670 m) and 10.3 mm from link5's (0.730 m), while the DA3 range is 0.793 m — the point is 29.4 mm outside the link5 visual envelope and 50.9 mm outside link6's (36.2 mm outside the link5 collision hull). So a robot-silhouette-edge pixel with a robot-plausible depth got its FK comparison from the far link2 (entry 1.082 m) and became a 42 mm-inflated external obstacle 36 mm from link5. The pixel RGB is (179,179,179); that it is visually the arm is Codex's reading (UNVERIFIED by me). This is why only 17-41 points per frame are `self`: `self` needs DA3 to agree with a convex envelope within 6 mm, while observed robot residuals are tens to hundreds of mm (−289, +104, −342 mm in the logged cases); robot-labelled disagreements go to `unresolved` (4.3-7.9k per frame once a robot mask exists), unlabelled ones split between `unresolved` (behind or near FK) and `external` (in front by > 20 mm or uncovered).

Codex check: robot_near_points step-4 numbers CONFIRMED (−288.6 mm, `link2_visual_envelope` 1.0819 m, DA3 z 0.7346, uv (290,6), provenance values). Step-49 link6 +103.81 mm CONFIRMED from the NPZ `unresolved_ray_residual_m` (+0.1038). Step-46 link5 −331.45 mm UNVERIFIED (not recomputed).

### 2.5 Grounding and the pixel convention (confidence: high)

Evidence: `code_trace_grounding_pixels.py`, `code_trace_step4_ray_context.py` (mask part).

`_lift` (grounding.py:69-122): region/view/mask checks (44-58, 70-74); depth raster = RGB raster here (512², so the pixel-centre affine 77 is identity); `contradiction_map[dr, dc] > 0 → contact_depth_crossview_conflict(view=name)` (81-82); patch of radius 2 px, ≥ 3 samples, spread ≤ max(8 mm, 2·error) (83-98); lift `point = (K⁻¹[u,v,1]·depth − t) @ R` (100-101); then for each independent other view (baseline > 1 mm, geometry.py:136-137) `_sample` (geometry.py:121-133): `difference = z − depth_other`, `tolerance = 0.02 + 0.02·max(|z|, |depth|)`, `front` iff `difference < −tolerance` → conflict (107-108). The logged step-1 evidence has `view: "external"`, i.e. the raise came from **line 81-82** (the external pixel was already flagged in `contradiction_map`, which `build_geometry` fills with the same `_sample` test at geometry.py:468-474), not from the per-call loop. Reproduction: depth 0.812775 m → point [−0.07806, −0.10718, 0.52186] → wrist uv [377.32, 338.91], predicted z 0.26312 m vs wrist DA3 0.30732 m → difference −44.21 mm, tolerance 26.15 mm → front. Codex's numbers CONFIRMED. The wrist `white_handle` SAM candidate (`f0:d4d814143bd2b099`) does not contain (339,377) but the model's wrist box [343,318,403,367] does — CONFIRMED. `_track_pixel` (125-182) was never reached in this run (same-frame shortcut 132-136; fixed-camera unchanged-appearance shortcut with gray diff ≤ 2 in a 35 px window 150-154; else LK flow + RANSAC partial affine with scale 0.65-1.5, 155-180).

Pixel convention: the model is sent `view.external_rgb_upright` (client.py:283-287) = `StepView._image`'s single horizontal mirror of the transport PNG (contact_skills.py:283); `frame_from_step_view` stores the same array as `CameraFrame.rgb` (bridge.py:76-89) and converts the calibration with `flip_axes = diag(1,−1,−1)` (74, 82); the NPZ saves `camera.rgb` (V2 scene.py:513-515). `_pixel_index` maps `[u,v]` → `(row = ⌊v+.5⌋, col = ⌊u+.5⌋)` with no flip (grounding.py:61-66). Checks: request #1's external and wrist PNGs are **byte-identical** to `camera_0_rgb`/`camera_1_rgb` (not to their mirrors); the NPZ external camera centre equals the metadata agentview position; truth origins (frame 0 == terminal, objects never moved) project to (144.4, 311.9) inside the model's `white_mug` box [85,223,191,326] and (314.6, 337.9) inside `yellow_white_mug` [263,250,377,353], and would fall outside if the raster were mirrored. Codex's NPZ convention statement is CONFIRMED; the earlier gpt_field L-R mirror defect does not recur in this path.

### 2.6 Source-binding dependency (confidence: high)

`_needs_source_binding` (executor.py:56-58) is true for any non-null `anchor`, any grounding, or non-free contact. `_ask` forces a perception job for every plan with targets/anchors (376-379) — 5 of the 18 jobs — and these are the frames that arrive at model-latency age. `_activate` (445-476) waits on it (454-455) before `_resolve`. In `_resolve` (410-444) the anchor correction at 438-442 is guarded by `candidate["skill"] == "move_to_pose"` on the **original** candidate, while `resolved["skill"]` was rewritten at 416; for `move_relative`, `current`/`original` (421-423) are computed and discarded. So a free `move_relative` with an anchor and no grounding **waits for the binding and never reads it** — CONFIRMED (Codex DEEP §2). The wait is not free of effect: `_consume_binding` also replaces the navigation `scene` (270). Waits measured from `segment_started` to `source_binding`: 4.99 s (step 4), 4.85 (6), 4.77 (48), 4.83 (61); at step 1 the 4.11 s wait happened in `_refresh` (244-252) because `scene` was still `None`. The three `move_relative` cases total 14.45 s. The correction path did run once: at policy step 45 the absolute `move_to_pose` [−0.09, −0.11, 0.64] was shifted by the handle's observed displacement to [−0.09602, −0.10807, 0.63597] (events idx 71).

### 2.7 Protocol-repair classes (confidence: high)

| run | error | validator line | what the model wrote | instructions/schema | verdict |
|---|---|---|---|---|---|
| 003 (#2, 14.62 s + repair #3 8.73 s) | `only held/released checkpoints have an object reference` | protocol.py:250-251 | `checkpoint {state: observe, object: white_mug}` | schema allows `object: id|null` for every state (50-53); client.py:92-95 says "checkpoint is null or {state:observe|held|released, object:id|null}. Its object is the STATE-CHECK object" and never says observe must be null | **harness contract inconsistency** (validator stricter than schema + text); still present in r3 |
| 002 (#7, #15, #29) | `anchored contract: only region targets have parent_id` | V1 client.py:220 (via protocol.py:179) | robot finger targets with `parent_id: robot_arm` | run-002 protocol.py had no normaliser; r3 added `_normalize_robot_parent_hints` (147-169) which nulls robot→robot parents | harness-side; fixed in r3 |
| 001 (#1, fatal: `SchemaError`, 0 actions, 118 s) | `attachment/release checkpoint requires object identity` | run-001 client.py:181-182 | segment `white_retreat_verify`: `object: null`, `checkpoint: released` after a `set_gripper open` segment | run-001 instructions said "released: AFTER opening and retreat, check separation" (a retreat is a free, object-null segment); r3 resolves identity from the preceding transition (protocol.py:238-249) and client.py:94-95 explicitly allows the free retreat | harness-side; fixed in r3; in run 001 it aborted the episode instead of repairing |

All three are strictness on redundant/optional fields; each costs a model round trip (here 23.4 s of the 106.7 s model time). `_protocol_repair` (executor.py:393-408) terminates the episode if the same state (rounded to 1 cm) produces a second repair.

### 2.8 Inventory (confidence: high for values/lines; the role tags are my classification)

`code_trace_inventory.py` asserts that each cited line contains the literal (79/79 pass) and prints the table appended in §7. Roles: 32 VETO, 12 SCALE, 7 MODEL (prediction constants), 6 CLASSIFY (identity thresholds that decide which tree a point enters), 9 GATE (waits/cadence/checkpoint evidence), 13 TERMINATE (fingerprint tolerances, set logic, budgets, stall). **Only `translation_a/b` and `rotation_a/b` (V1 motion.py:47-51) document a measured source** ("Fit from public robot response logs"); `TRANSLATION_SCALE_M`/profile caps come from configuration; everything else is hand-set.

Distinct rules that can produce a non-nominal step, counted from the code (not from this run):
* `CommandFilter.filter`/`_assess` (motion.py:261-365): 16 — invalid action (280-281); joint feedback unavailable (285-286); 5 `_prepare` PlanningErrors (65, 73, 76, 40, 94); `payload_extent_unknown` (289-297); `scene_expired` (303); age/response slow limit (308-310); `joint_limit`, self-collision, payload-robot, external surface intersection (via `_check`, surfaced as `external_or_robot_constraint` 232-233); `unresolved_swept_region` (236-237); `held_orientation_constraint` (238-241); `jaw_sweep_constraint` (248-249); `unresolved_jaw_sweep` (251-252); `unresolved_nearby_slowdown` (253-257). Six option variants (`scaled`, `rotation_first`, `translation_first`, `local_tangent ±`, `uncertainty_slowdown`) are the non-nominal outputs.
* Executor (executor.py): `anchor_changed_beyond_local_correction` (440-441); grounding unresolved (≈22 `GroundingUnavailable` reasons, grounding.py); fragment rejected at construction (`target_envelope_rejected`/`route_unavailable`, fragments.py:283-311); `recoveries` skip (496-518); `failed_segments` repeat → blocked (484-485); 8-iteration local cycle → handoff (633, 662); checkpoint `*_evidence_unresolved`/`checkpoint_object_unresolved` (568-594); `repeated_observation_without_changed_evidence` (387-388); `protocol_repair_exhausted_without_changed_state` (405-406); `finish_without_release` (365-366); `public_robot_state_or_calibration_missing` (621-622); `perception_unavailable` after 15 s (230-236, an episode error); the source-binding wait (454-455) delays but does not veto.
* Fragment primitive: `segment_stall`, `segment_budget_exhausted`, `execution_budget_exhausted`, `maintained_grip_gap_changed` (fragments.py:380-412); the 0.10 m per-step candidate cap (339-343).
In this run 7 of these fired: `scene_expired` (4×), age limit (49 steps), `external_or_robot_constraint`, `unresolved_swept_region`, recoveries skip (4×), failed-segments repeat (1×), grounding `contact_depth_crossview_conflict` (1×).

### 2.9 Assessment of Codex's proposed fixes (my judgement, labelled as such)

REPORT "下一步应修正的范围" / DEEP "建议的优先级":

1. *Separate `scene_expired` from blocker memory; wait for an in-flight frame; refresh the current observation; only true perception failure is infrastructure.* — **Removes the terminal path**: without the fingerprint, `_recover` would refresh at step 59 and step 61 (as it did at 6 and 49). It does **not** change: the expiry itself (every plan after a > ~15 s request still arrives expired because model latency is counted as age), the 5 s slow mode, or the binding waits. Judgement: correct and necessary, but it converts a terminal bug into a recurring ~4.6 s refresh after every model call.
2. *Binding only updates `source_scene`; navigation scene independently picks the latest available observation by true capture time.* — Would stop `scene` being replaced by a model-aged frame, but at step 61 the latest frame (59) was 30.8 s old too, so by itself it would still have returned `scene_expired`; the useful part is "refresh by true capture time", i.e. submit a new job at activation. Combined with DEEP §2's "dependency by actual data use" (skip the wait for `move_relative` with an anchor) it would recover the ~14.5 s of waits measured here. Judgement: partly effective; must include the new-submit path.
3. *Keep dedup for real geometric blockers; keep distinguishing single-view robot-near surfaces from external obstacles; do not delete all unresolved.* — Does not change the mechanism in 2.4: robot-edge pixels with robot-plausible depth outside the tight convex silhouettes still become `foreground` externals, and robot-labelled points still populate a 7.9k-point `unresolved` tree whose 0.1 mm deepening rule vetoes approach. DEEP §3's direction ("the robot's position comes from joints + geometry; vision confirms ownership/occlusion") is the right structural statement but is not a fix yet; the specific knob visible in the code is the pixel/ray margin around FK silhouettes (currently 0) and which envelope the residual is taken against.
4. *Throughput (same-frame re-processing, repeated collision computation).* — Addresses the 0.45 s/step filter cost and the ~3.6 s same-frame republishes; does not touch the 5 mm cap.

What remains structurally after all four (judgement): (i) wall-clock scene age in a step-frozen simulator, with model latency inside it; (ii) `stale_slow_s = 5` below the minimum publish latency (4.44 s + overhead), so the 5 mm cap is permanent, and `unresolved_nearby_slowdown` reinstates it on 44/51 steps anyway; (iii) ~42 mm inflation around every single-view DA3 point (20 + ~10-16 + 3 + ~7 mm), including the robot's own edge pixels; (iv) a ladder that can accept a null action indefinitely; (v) episode-long fingerprint memory keyed on local state; (vi) protocol strictness classes that each cost a round trip. Against the user's rule ("prefer removing vetoes over adding thresholds; derive parameters from measurement"): 77 of 79 inventoried parameters are hand-set, and the two measured ones (OSC a/b) are the only ones that predicted this run's behaviour correctly (1.266 vs 1.256 mm/step).

---

## 3. Numbers table

| quantity | value | source |
|---|---:|---|
| online wall at terminal | 208.387 s, policy step 61 | events terminal; trace policy_terminal |
| scene age at the four `scene_expired` | 21.52 (step 6), ≈20.40 (49), 20.048 (59), 30.611 (61) s | terminal_chain.py; events idx 100, 109 |
| age at bind: steps 1/4/6/48/61 | 30.66 / 13.95 / 21.52 / 19.79 / 30.60 s | terminal_chain.py |
| decomposition (model + perception + wait) | 26.55+3.68+0.43; 8.73+4.80+0.43; 16.45+4.64+0.44; 14.77+4.60+0.43; 25.57+4.60+0.43 s | terminal_chain.py |
| frame 59 published / step-59 handoff | 182.10 s / 177.55 s online | snapshots.jsonl; events idx 101 |
| robot state 49→59 / 59→61 | 0.845 mm, 0.00087 rad, 0.050 mm / 0.000 mm, 0 rad, 0.008 mm | feedback states |
| step 6 vs 49 pose | 48.13 mm | feedback states |
| fingerprint thresholds | 10 mm, 0.1 rad, 10 mm fingers, 0.05 rad joints, 20 mm location, 8 px | executor.py:108-116 |
| `TRANSLATION_SCALE_M` / `ROTATION_SCALE_RAD` | 0.10 m / 0.5 rad | configuration.json; action.py:23-24 |
| logged `scale` reproduced | 51/51 | slow_mode.py |
| scene age over fragment steps | min 5.398, median 12.382, max 19.806 s; 51/51 > 5 s | slow_mode.py |
| `response_model_slowdown` fired | 0/51 | trace motion_evidence |
| max commanded translation; steps at 5.000 mm | 5.000 mm; 37 | slow_mode.py |
| measured per-step translation (median) vs model | 1.256 mm vs 0.2533×5 = 1.266 mm | slow_mode.py |
| steps with `unknown_nearby_points > 0` | 44/51 (521-1261) | slow_mode.py |
| 50 mm segment | 39 steps, 47.37 mm path, 29.2 s first→last action feedback | slow_mode.py; feedback at_s |
| rotation_first null actions | 8 steps (trace 52-59): 0 mm, 0.00015 rad, measured ≤ 0.13 mm | terminal_chain.py |
| min publish latency | 4.437 s (frame 49 rev 14) | snapshots.jsonl |
| step-4 blocker: overlap / band / sigma / inflation / hull distance | 5.88 / 7.18 / 31.75 (20+11.75) / 41.92 / 36.04 mm | geometry_margins.py |
| step-46: link2, link5 | 27.16 = 3+1.55+28.97−6.35; 29.07 = 3+7.11+29.50−10.54 mm | geometry_margins.py |
| step-49 unresolved deepening / band | 0.056-0.177 mm / 5.8-7.4 mm; tolerance 0.1 mm | geometry_margins.py |
| scene voxel after coarsening; points kept | 6.25 mm; 25,255 of 43,585 (frame 4) | geometry_margins.py |
| step-4 pixel / DA3 z / 5×5 span / tolerance | (290,6) / 0.7346 m / 26.28 mm / 34.77 mm | geometry_margins.py |
| step-4 FK: covering envelope, entry, residual | link2_visual_envelope, 1.0819 m, −0.2886 m | geometry_margins.py (Codex −0.28857) |
| step-4 pixel vs silhouettes | link2 +39.6, link6 −1.4, link7 −6.8, link5 −13.0 px | step4_ray_context.py |
| step-4 ray miss distance | link6 1.1 mm @0.649 m, link7 6.0 mm @0.670, link5 10.3 mm @0.730 | step4_ray_context.py |
| robot_query_points frames 0-4 / 5+ | 0 / 6578-11035 | snapshots.jsonl |
| grounding: depth, wrist z, wrist DA3, diff, tol | 0.812775, 0.26312, 0.30732 m, −44.21, 26.15 mm | grounding_pixels.py |
| request PNG == NPZ raster | True (external and wrist); mirrored False | grounding_pixels.py |
| truth origins in model boxes | white (144.4,311.9) in [85,223,191,326]; yellow (314.6,337.9) in [263,250,377,353] | grounding_pixels.py |
| binding waits | 4.11, 4.99, 4.85, 4.77, 4.83 s (three move_relative: 14.45 s) | events segment_started→source_binding |
| protocol repairs cost (run 003) | 14.62 s + 8.73 s | events model_request #2, #3 |
| inventory | 79 parameters, 79/79 line checks, 2 with measured source | inventory.py |
| evaluator forbidden contacts | 0 (1587 checks) | terminal_evaluator_status.json |

## 4. What I could not verify

* Joint positions at steps 49/59/61 are not logged (trace carries state8 only); the joint clause of `same()` is inferred from the identical key string. The exact sha256 `42435e…` was not recomputed for the same reason.
* Step-46 FK residual −331.45 mm (Codex) not recomputed; only the step-4 FK and the step-49 NPZ residual were reproduced.
* That pixel (290,6) is visually the robot arm is Codex's reading of the image; I only have RGB (179,179,179) and the FK silhouette distances.
* Whether DA3, calibration or the convex envelopes carry the depth disagreement cannot be separated from saved data (same limit Codex states).
* `scene.contradiction_map` at the step-1 source pixel is not saved; the line-81 attribution rests on the logged `view: "external"` and on the identical geometric test reproducing the conflict.
* Age at the step-49 expiry (≈20.40 s) uses the frame-49 capture time as a proxy for the act() start; the step-59/61 ages are logged directly.
* Clock equivalence `perf_counter` (motion.py) vs `monotonic` (events) is assumed from Linux CLOCK_MONOTONIC; the step-61 cross-check agrees to 0.001 s.
* Nothing after step 61 is inferred; "would have" statements above are code semantics, not run predictions.

## 5. Figure

`/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/figures/code_trace_scene_age_timeline.png` — scene age at each of the 51 dispatched fragment commands against the 5 s and 20 s thresholds, with the six model requests and the four `scene_expired` events.

## 6. Scripts (python -I, `.venv-foundation-vision`)

* `/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/scripts/code_trace_terminal_chain.py` — bindings/ages, expiry ages, `same()` test, set replay, rotation_first stretch.
* `/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/scripts/code_trace_slow_mode.py` — limit recomputation for 51 steps, caps, OSC gain, nearby count, latency.
* `/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/scripts/code_trace_geometry_margins.py` — margins for the three rejections, step-4 provenance, classification sweep, FK re-check.
* `/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/scripts/code_trace_step4_ray_context.py` — silhouette/ray distances per link, wrist mask containment.
* `/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/scripts/code_trace_grounding_pixels.py` — grounding reproduction, PNG vs NPZ, truth projections.
* `/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/scripts/code_trace_inventory.py` — self-checking parameter inventory (table in §7).
* `/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/scripts/code_trace_figure_timeline.py` — the figure.

## 7. Inventory table (generated by `code_trace_inventory.py`)

| role | parameter | value | file:line | origin | effect |
|---|---|---|---|---|---|
| TERMINATE-chain | unavailable_scene_s | 20 s | foundation_vision_harness_V1/motion.py:54 | hand-set ("Generic execution settings") | age>20 -> reobserve/scene_expired (V2 motion.py:303-304); feeds recovery fingerprint |
| SCALE | stale_slow_s | 5 s | foundation_vision_harness_V1/motion.py:53 | hand-set | age>5 -> limit=min(1, .005/len, .03/ang) (V2 motion.py:308-310) |
| SCALE | unknown_command_m | 5 mm | foundation_vision_harness_V2/motion.py:27 | hand-set | translation cap when slow; also unresolved_nearby_slowdown veto (256) |
| SCALE | unknown_rotation_rad | .03 rad | foundation_vision_harness_V2/motion.py:28 | hand-set | rotation cap when slow; nearby-slowdown veto |
| SCALE | joint_prediction_limit_rad | .10 rad | foundation_vision_harness_V1/motion.py:46 | hand-set | prediction residual above -> _response_needs_slow=True (V2 motion.py:392-400) |
| SCALE | joint_error_floor_rad | .003 rad | foundation_vision_harness_V1/motion.py:45 | hand-set | floor of per-joint band used by _part_band -> motion_band inflation |
| SCALE | ladder scales | 1, .5, .25; tangent .5/sqrt2; slow<.25 | foundation_vision_harness_V2/motion.py:314 | hand-set | alternative options (313-340); label nominal only if scale==1 (316) |
| MODEL | translation_a / translation_b | .711 / .0732 | foundation_vision_harness_V1/motion.py:48 | MEASURED: "Fit from public robot response logs, inherited from uc7.2 EXC-0 plan" (line 47) | OSC response prediction; steady-state gain b/(1-a)=.253 |
| MODEL | rotation_a / rotation_b | .90 / .027 | foundation_vision_harness_V1/motion.py:50 | MEASURED (same comment) | rotation response prediction |
| MODEL | prediction_steps | 3 | foundation_vision_harness_V1/motion.py:44 | hand-set | horizon of predicted q checked (_assess 227) |
| MODEL | control_period_s | .05 s | foundation_vision_harness_V1/motion.py:31 | simulator control period | prediction integration step |
| MODEL | jacobian_damping | .008 | foundation_vision_harness_V1/motion.py:52 | hand-set | damped pseudo-inverse in _prediction (397) |
| MODEL | band growth | sqrt(step), .25*step | foundation_vision_harness_V1/motion.py:403 | hand-set | joint band per prediction step |
| MODEL | second-order band term | .5*angle^2 | foundation_vision_harness_V1/motion.py:193 | hand-set | _part_band lever-arm inflation = motion_band |
| VETO | collision_margin_m | 3 mm | foundation_vision_harness_V1/motion.py:40 | hand-set | added to every hull test (_check 230, 220) |
| VETO | conflict test | margin+sigma-phi >= 0 | foundation_vision_harness_V1/motion.py:252 | rule | point counts as intersecting when within margin+sigma of hull |
| VETO | point_position_error_m (single view) | 20 mm | foundation_vision_harness_V2/scene.py:344 | hand-set via tolerance_abs_m | sigma component for points without a second view |
| VETO | observed_sigma_floor_m | 5 mm | foundation_vision_harness_V1/scene.py:36 | hand-set | sigma for crossview-supported points |
| VETO | tolerance_abs_m | 20 mm | foundation_vision/geometry.py:32 | hand-set ("engineering acceptance") | crossview agreement; also single-view position error; grounding tolerance |
| VETO | tolerance_rel | 2 % | foundation_vision/geometry.py:33 | hand-set | depth-proportional part of crossview tolerance |
| VETO | representation radius | voxel coarsening x1.25 | foundation_vision_harness_V1/scene.py:97 | rule | merged-cell radius added to sigma (V2 motion.py:87) |
| VETO | max_scene_points | 30000 | foundation_vision_harness_V1/scene.py:32 | hand-set | budget that triggers voxel coarsening (radius ~12 mm in this run) |
| VETO | voxel_m (scene) | 5 mm | foundation_vision_harness_V1/scene.py:31 | hand-set | base voxel of scene representation |
| VETO | nonworsening slack | 1e-6 | foundation_vision_harness_V1/motion.py:277 | rule | existing overlap may not deepen at all |
| VETO | cell token grid | 20 mm | foundation_vision_harness_V1/motion.py:259 | hand-set | conflict identity per 2 cm cell (also enters fingerprints via conflicts keys? no: only part/point) |
| VETO | joint limits | kinematics.low/high | foundation_vision_harness_V1/motion.py:201 | robot XML | joint_limit veto |
| VETO | self-collision adjacency | groups differ by >1 | foundation_harness/robot_geometry.py:300 | rule | GJK self collision veto (V1 _check 207-210) |
| VETO | unknown_surface_margin_m | 2 mm | foundation_vision_harness_V2/motion.py:30 | hand-set | band = radius+.002 (193) |
| VETO | scene_position_tolerance_m | 0.1 mm | foundation_vision_harness_V2/motion.py:32 | hand-set | deepening by >0.1 mm inside band = "entered" (199-200) |
| VETO | minimum_body_motion_m | 0.2 mm | foundation_vision_harness_V2/motion.py:31 | hand-set | bodies moving less are not checked (168) |
| SCALE | unknown_proximity_m | 15 mm | foundation_vision_harness_V2/motion.py:29 | hand-set | nearby zone -> unresolved_nearby_slowdown (194, 253-257) |
| VETO | unresolved_position_error_m default | 20 mm | foundation_vision_harness_V2/motion.py:96 | hand-set | proximity zone width |
| VETO | held upright limit | .10 rad | foundation_vision_harness_V2/motion.py:240 | hand-set | held_orientation_constraint |
| VETO | jaw increment | 3 mm/step | foundation_vision_harness_V2/motion.py:243 | hand-set | jaw sweep checks at .5 and 1.0 of increment (245) |
| CLASSIFY | self_surface_band_m | 6 mm | foundation_vision_harness_V1/scene.py:35 | hand-set | near_surface/self band (V2 scene.py:229) |
| CLASSIFY | foreground threshold | residual < -max(error, band) = -20 mm | foundation_vision_harness_V2/scene.py:228 | rule | in front of FK by >20 mm => external even without robot mask or second view (234) |
| CLASSIFY | depth_boundary_radius_px | 2 px | foundation_vision_harness_V2/scene.py:30 | hand-set | single-view discontinuity -> disputed |
| CLASSIFY | image_border_margin_px | 2 px | foundation_vision_harness_V2/scene.py:31 | hand-set | single-view border -> disputed |
| CLASSIFY | retention_s | 15 s | foundation_vision_harness_V1/scene.py:34 | hand-set | memory of unobserved surfaces (V2 scene.py:386,431) |
| CLASSIFY | min_crossview_support | 2 | foundation_vision/geometry.py:34 | hand-set | corroboration |
| GATE | refresh_steps / min_refresh_interval_s | 10 steps / .5 s | foundation_vision_harness_V1/scene.py:29 | hand-set | cadence of background refresh (submit 321-324) |
| GATE | capture timestamp | first submit() time of observation | foundation_vision_harness_V1/scene.py:302 | rule | model latency counts toward scene age |
| TERMINATE | fingerprint same(): position | 10 mm | foundation_vision_harness_V2/executor.py:108 | hand-set | recovery identity |
| TERMINATE | fingerprint same(): angle | .1 rad | foundation_vision_harness_V2/executor.py:108 | hand-set | recovery identity |
| TERMINATE | fingerprint same(): fingers | 10 mm | foundation_vision_harness_V2/executor.py:109 | hand-set | recovery identity |
| TERMINATE | fingerprint same(): joints | .05 rad | foundation_vision_harness_V2/executor.py:113 | hand-set | recovery identity |
| TERMINATE | fingerprint same(): location/pixel | 20 mm / 8 px | foundation_vision_harness_V2/executor.py:116 | hand-set | blocker identity |
| TERMINATE | recoveries memory | once per fingerprint, never cleared | foundation_vision_harness_V2/executor.py:496 | rule | second occurrence skips refresh (516-518) |
| TERMINATE | failed_segments repeat | any repeat -> blocked | foundation_vision_harness_V2/executor.py:484 | rule | terminal recovery_exhausted_without_changed_evidence |
| TERMINATE | local alternatives per act | 8 | foundation_vision_harness_V2/executor.py:633 | hand-set | local_recovery_cycle handoff (662) |
| GATE | perception_wait_s | 15 s | foundation_vision_harness_V2/executor.py:32 | hand-set | RuntimeError perception_unavailable (236) = episode error |
| VETO | anchor_update_limit_m | 30 mm | foundation_vision_harness_V2/executor.py:33 | hand-set | anchor_changed_beyond_local_correction (440-441) |
| GATE | empty_gap_mm | 3 mm | foundation_vision_harness_V2/executor.py:34 | hand-set | hold confirmation |
| GATE | hold evidence | .008/.01/2*err/.003 | foundation_vision_harness_V2/executor.py:539 | hand-set | held checkpoint |
| GATE | release evidence | .012/.01/2*err/.005 | foundation_vision_harness_V2/executor.py:561 | hand-set | released checkpoint |
| TERMINATE | observe-repeat key rounding | state round 3 | foundation_vision_harness_V2/executor.py:386 | hand-set | repeated_observation_without_changed_evidence |
| TERMINATE | protocol-repeat key rounding | state round 2 | foundation_vision_harness_V2/executor.py:397 | hand-set | protocol_repair_exhausted_without_changed_state |
| GATE | source binding dependency | anchor or grounding or contact | foundation_vision_harness_V2/executor.py:57 | rule | blocks activation until the post-model frame is published (455) |
| SCALE | HoldingActionAdapter max_rotation_rad | .1 rad | foundation_vision_harness_V2/executor.py:150 | hand-set | fragment rotation command cap |
| VETO | crossview depth test | front if z-depth < -(.02+.02*max) | foundation_vision_harness_V2/grounding.py:107 | rule via GeometryConfig | contact_depth_crossview_conflict |
| VETO | max_position_error_m | 40 mm | foundation_vision_harness_V2/grounding.py:24 | hand-set | contact_position_error_unresolved |
| VETO | min_patch_spread_m / 2*error | 8 mm / 40 mm | foundation_vision_harness_V2/grounding.py:27 | hand-set | contact_depth_discontinuity (97) |
| VETO | patch_radius_px / min_patch_samples | 2 px / 3 | foundation_vision_harness_V2/grounding.py:25 | hand-set | contact_depth_patch_insufficient |
| VETO | max_correction_m | 50 mm | foundation_vision_harness_V2/grounding.py:22 | hand-set | contact_correction_exceeds_local_scope |
| VETO | max_reference_motion_m | 50 mm | foundation_vision_harness_V2/grounding.py:23 | hand-set | contact_reference_changed |
| VETO | tracking_radius_px | 35 px | foundation_vision_harness_V2/grounding.py:28 | hand-set | pixel tracking window |
| VETO | unchanged-appearance test | gray diff <= 2 | foundation_vision_harness_V2/grounding.py:153 | hand-set | reuse same ray |
| VETO | flow back-projection / RANSAC / scale | 1.5 px / 2 px / .65-1.5 | foundation_vision_harness_V2/grounding.py:166 | hand-set | correspondence vetoes (157-175) |
| VETO | standoff range | 0-.20 m | foundation_vision_harness_V2/grounding.py:251 | hand-set | invalid_contact_standoff |
| SCALE | TRANSLATION_SCALE_M | max(.05, env) = 0.10 here | action.py:23 | config (GPT_FIELD_USER_CHECK_TRANSIT_ACTION_M=0.10) | normalized action -> metres |
| SCALE | ROTATION_SCALE_RAD | .5 rad | action.py:24 | controller interface | normalized rotation -> rad |
| SCALE | transit action_translation_m | 0.10 m (env) | agent_speedup_v2_user_check_fragments.py:29 | config | per-step candidate cap before the filter |
| SCALE | contact action_translation_m | 5 mm | agent_speedup_v2_user_check_fragments.py:32 | hand-set | contact profile step |
| VETO | transit envelope | .50 m / 1.2 rad | agent_speedup_v2_user_check_fragments.py:28 | hand-set | target_envelope_rejected |
| VETO | contact envelope | .08 m / .5 rad | agent_speedup_v2_user_check_fragments.py:31 | hand-set | target_envelope_rejected |
| GATE | arrival tolerance transit | 4 mm / .06 rad | agent_speedup_v2_user_check_fragments.py:30 | hand-set | pose_arrived |
| TERMINATE-seg | stall detector | 16 steps min, 12 window, .8 mm | agent_speedup_v2_user_check_fragments.py:45 | hand-set | segment_stall handoff |
| TERMINATE-seg | budgets | 120 / 240 steps | agent_speedup_v2_user_check_fragments.py:25 | hand-set | segment/execution budget exhausted |
| GATE | protocol max_steps | transit 120, contact 80, open 16, close 20 | foundation_vision_harness_V2/protocol.py:132 | hand-set | primitive budgets |

rows: 79; line checks failed: 0
rows by role: {'TERMINATE-chain': 1, 'SCALE': 12, 'MODEL': 7, 'VETO': 32, 'CLASSIFY': 6, 'GATE': 9, 'TERMINATE': 10, 'TERMINATE-seg': 2}
parameters with a documented measured source: ['translation_a / translation_b', 'rotation_a / rotation_b']
