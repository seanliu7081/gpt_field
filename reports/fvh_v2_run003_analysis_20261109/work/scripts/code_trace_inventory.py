#!/usr/bin/env python
"""code_trace: self-checking inventory of numeric parameters that can veto, scale, gate or terminate motion.

Each row names (file, line, literal) and this script asserts the literal is present on that line of the
frozen source_at_launch tree, then prints a markdown table.  'origin' says whether the code/docstring
documents a measured source for the value; everything else is hand-set.
"""
import sys
SRC = '/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003/source_at_launch/src/gpt_field'
V2M, V1M, EXE = 'foundation_vision_harness_V2/motion.py', 'foundation_vision_harness_V1/motion.py', 'foundation_vision_harness_V2/executor.py'
V2S, V1S, GRD = 'foundation_vision_harness_V2/scene.py', 'foundation_vision_harness_V1/scene.py', 'foundation_vision_harness_V2/grounding.py'
FVG, FRG, ACT, RBG, PRO = 'foundation_vision/geometry.py', 'agent_speedup_v2_user_check_fragments.py', 'action.py', 'foundation_harness/robot_geometry.py', 'foundation_vision_harness_V2/protocol.py'

# (role, name, value, file, line, literal-on-line, origin, effect)
ROWS = [
 # ---- command filter: time/freshness
 ('TERMINATE-chain', 'unavailable_scene_s', '20 s', V1M, 54, 'unavailable_scene_s: float = 20.', 'hand-set ("Generic execution settings")', 'age>20 -> reobserve/scene_expired (V2 motion.py:303-304); feeds recovery fingerprint'),
 ('SCALE', 'stale_slow_s', '5 s', V1M, 53, 'stale_slow_s: float = 5.', 'hand-set', 'age>5 -> limit=min(1, .005/len, .03/ang) (V2 motion.py:308-310)'),
 ('SCALE', 'unknown_command_m', '5 mm', V2M, 27, 'unknown_command_m: float = .005', 'hand-set', 'translation cap when slow; also unresolved_nearby_slowdown veto (256)'),
 ('SCALE', 'unknown_rotation_rad', '.03 rad', V2M, 28, 'unknown_rotation_rad: float = .03', 'hand-set', 'rotation cap when slow; nearby-slowdown veto'),
 ('SCALE', 'joint_prediction_limit_rad', '.10 rad', V1M, 46, 'joint_prediction_limit_rad: float = .10', 'hand-set', 'prediction residual above -> _response_needs_slow=True (V2 motion.py:392-400)'),
 ('SCALE', 'joint_error_floor_rad', '.003 rad', V1M, 45, 'joint_error_floor_rad: float = .003', 'hand-set', 'floor of per-joint band used by _part_band -> motion_band inflation'),
 ('SCALE', 'ladder scales', '1, .5, .25; tangent .5/sqrt2; slow<.25', V2M, 314, 'for scale in (limit, limit*.5, limit*.25):', 'hand-set', 'alternative options (313-340); label nominal only if scale==1 (316)'),
 ('MODEL', 'translation_a / translation_b', '.711 / .0732', V1M, 48, 'translation_a: float = .711', 'MEASURED: "Fit from public robot response logs, inherited from uc7.2 EXC-0 plan" (line 47)', 'OSC response prediction; steady-state gain b/(1-a)=.253'),
 ('MODEL', 'rotation_a / rotation_b', '.90 / .027', V1M, 50, 'rotation_a: float = .90', 'MEASURED (same comment)', 'rotation response prediction'),
 ('MODEL', 'prediction_steps', '3', V1M, 44, 'prediction_steps: int = 3', 'hand-set', 'horizon of predicted q checked (_assess 227)'),
 ('MODEL', 'control_period_s', '.05 s', V1M, 31, 'control_period_s: float = .05', 'simulator control period', 'prediction integration step'),
 ('MODEL', 'jacobian_damping', '.008', V1M, 52, 'jacobian_damping: float = .008', 'hand-set', 'damped pseudo-inverse in _prediction (397)'),
 ('MODEL', 'band growth', 'sqrt(step), .25*step', V1M, 403, 'band = self._error*np.sqrt(step)+np.abs(null_velocity)*self.config.control_period_s*.25*step', 'hand-set', 'joint band per prediction step'),
 ('MODEL', 'second-order band term', '.5*angle^2', V1M, 193, 'return float(lever @ (angles+.5*angles**2))', 'hand-set', '_part_band lever-arm inflation = motion_band'),
 # ---- command filter: external surfaces
 ('VETO', 'collision_margin_m', '3 mm', V1M, 40, 'collision_margin_m: float = .003', 'hand-set', 'added to every hull test (_check 230, 220)'),
 ('VETO', 'conflict test', 'margin+sigma-phi >= 0', V1M, 252, 'depths = margin+self._sigma[indices]-phi', 'rule', 'point counts as intersecting when within margin+sigma of hull'),
 ('VETO', 'point_position_error_m (single view)', '20 mm', V2S, 344, 'raw_error = np.where(source_support[finite] >= 2, self.config.observed_sigma_floor_m,', 'hand-set via tolerance_abs_m', 'sigma component for points without a second view'),
 ('VETO', 'observed_sigma_floor_m', '5 mm', V1S, 36, 'observed_sigma_floor_m: float = 0.005', 'hand-set', 'sigma for crossview-supported points'),
 ('VETO', 'tolerance_abs_m', '20 mm', FVG, 32, 'tolerance_abs_m: float = 0.02', 'hand-set ("engineering acceptance")', 'crossview agreement; also single-view position error; grounding tolerance'),
 ('VETO', 'tolerance_rel', '2 %', FVG, 33, 'tolerance_rel: float = 0.02', 'hand-set', 'depth-proportional part of crossview tolerance'),
 ('VETO', 'representation radius', 'voxel coarsening x1.25', V1S, 97, 'voxel *= max(1.25, np.sqrt(len(indices) / limit))', 'rule', 'merged-cell radius added to sigma (V2 motion.py:87)'),
 ('VETO', 'max_scene_points', '30000', V1S, 32, 'max_scene_points: int = 30000', 'hand-set', 'budget that triggers voxel coarsening (radius ~12 mm in this run)'),
 ('VETO', 'voxel_m (scene)', '5 mm', V1S, 31, 'voxel_m: float = 0.005', 'hand-set', 'base voxel of scene representation'),
 ('VETO', 'nonworsening slack', '1e-6', V1M, 277, 'return (not (set(after)-set(before)) and all(value <= before[key]+1e-6 for key,value in after.items()))', 'rule', 'existing overlap may not deepen at all'),
 ('VETO', 'cell token grid', '20 mm', V1M, 259, 'token = owner or "cell:"+",".join(map(str, np.floor(self._points[index]/.02).astype(int)))', 'hand-set', 'conflict identity per 2 cm cell (also enters fingerprints via conflicts keys? no: only part/point)'),
 ('VETO', 'joint limits', 'kinematics.low/high', V1M, 201, 'if np.any(q <= self.kinematics.low) or np.any(q >= self.kinematics.high):', 'robot XML', 'joint_limit veto'),
 ('VETO', 'self-collision adjacency', 'groups differ by >1', RBG, 300, 'if abs(first.group-second.group) <= 1:', 'rule', 'GJK self collision veto (V1 _check 207-210)'),
 # ---- command filter: unresolved material
 ('VETO', 'unknown_surface_margin_m', '2 mm', V2M, 30, 'unknown_surface_margin_m: float = .002', 'hand-set', 'band = radius+.002 (193)'),
 ('VETO', 'scene_position_tolerance_m', '0.1 mm', V2M, 32, 'scene_position_tolerance_m: float = .0001', 'hand-set', 'deepening by >0.1 mm inside band = "entered" (199-200)'),
 ('VETO', 'minimum_body_motion_m', '0.2 mm', V2M, 31, 'minimum_body_motion_m: float = .0002', 'hand-set', 'bodies moving less are not checked (168)'),
 ('SCALE', 'unknown_proximity_m', '15 mm', V2M, 29, 'unknown_proximity_m: float = .015', 'hand-set', 'nearby zone -> unresolved_nearby_slowdown (194, 253-257)'),
 ('VETO', 'unresolved_position_error_m default', '20 mm', V2M, 96, 'error = _array(evidence, "unresolved_position_error_m", len(unknown), .02)', 'hand-set', 'proximity zone width'),
 ('VETO', 'held upright limit', '.10 rad', V2M, 240, 'if np.arccos(np.clip(up@np.array([0., 0., 1.]), -1., 1.)) > .10:', 'hand-set', 'held_orientation_constraint'),
 ('VETO', 'jaw increment', '3 mm/step', V2M, 243, 'next_fingers = state[6:8]+np.clip(destination-state[6:8], -.003, .003)', 'hand-set', 'jaw sweep checks at .5 and 1.0 of increment (245)'),
 # ---- scene identity (feeds which tree a point enters)
 ('CLASSIFY', 'self_surface_band_m', '6 mm', V1S, 35, 'self_surface_band_m: float = 0.006', 'hand-set', 'near_surface/self band (V2 scene.py:229)'),
 ('CLASSIFY', 'foreground threshold', 'residual < -max(error, band) = -20 mm', V2S, 228, 'foreground = projected & (residual < -np.maximum(error, surface_band_m))', 'rule', 'in front of FK by >20 mm => external even without robot mask or second view (234)'),
 ('CLASSIFY', 'depth_boundary_radius_px', '2 px', V2S, 30, 'depth_boundary_radius_px: int = 2', 'hand-set', 'single-view discontinuity -> disputed'),
 ('CLASSIFY', 'image_border_margin_px', '2 px', V2S, 31, 'image_border_margin_px: int = 2', 'hand-set', 'single-view border -> disputed'),
 ('CLASSIFY', 'retention_s', '15 s', V1S, 34, 'retention_s: float = 15.0', 'hand-set', 'memory of unobserved surfaces (V2 scene.py:386,431)'),
 ('CLASSIFY', 'min_crossview_support', '2', FVG, 34, 'min_crossview_support: int = 2', 'hand-set', 'corroboration'),
 ('GATE', 'refresh_steps / min_refresh_interval_s', '10 steps / .5 s', V1S, 29, 'refresh_steps: int = 10', 'hand-set', 'cadence of background refresh (submit 321-324)'),
 ('GATE', 'capture timestamp', 'first submit() time of observation', V1S, 302, 'at = old_capture[0] if old_capture is not None else now', 'rule', 'model latency counts toward scene age'),
 # ---- executor
 ('TERMINATE', 'fingerprint same(): position', '10 mm', EXE, 108, 'if (np.linalg.norm(a["position"] - b["position"]) > .01 or angle > .1', 'hand-set', 'recovery identity'),
 ('TERMINATE', 'fingerprint same(): angle', '.1 rad', EXE, 108, 'angle > .1', 'hand-set', 'recovery identity'),
 ('TERMINATE', 'fingerprint same(): fingers', '10 mm', EXE, 109, 'or np.max(np.abs(a["fingers"] - b["fingers"])) > .01):', 'hand-set', 'recovery identity'),
 ('TERMINATE', 'fingerprint same(): joints', '.05 rad', EXE, 113, 'if "joints" in a and np.max(np.abs(a["joints"] - b["joints"])) > .05:', 'hand-set', 'recovery identity'),
 ('TERMINATE', 'fingerprint same(): location/pixel', '20 mm / 8 px', EXE, 116, 'for field, tolerance in (("location", .02), ("pixel_patch", 8.)):', 'hand-set', 'blocker identity'),
 ('TERMINATE', 'recoveries memory', 'once per fingerprint, never cleared', EXE, 496, 'if not keys <= self.recoveries:', 'rule', 'second occurrence skips refresh (516-518)'),
 ('TERMINATE', 'failed_segments repeat', 'any repeat -> blocked', EXE, 484, 'if fingerprints & self.failed_segments:', 'rule', 'terminal recovery_exhausted_without_changed_evidence'),
 ('TERMINATE', 'local alternatives per act', '8', EXE, 633, 'for _ in range(8):', 'hand-set', 'local_recovery_cycle handoff (662)'),
 ('GATE', 'perception_wait_s', '15 s', EXE, 32, 'perception_wait_s: float = 15.', 'hand-set', 'RuntimeError perception_unavailable (236) = episode error'),
 ('VETO', 'anchor_update_limit_m', '30 mm', EXE, 33, 'anchor_update_limit_m: float = .03', 'hand-set', 'anchor_changed_beyond_local_correction (440-441)'),
 ('GATE', 'empty_gap_mm', '3 mm', EXE, 34, 'empty_gap_mm: float = 3.', 'hand-set', 'hold confirmation'),
 ('GATE', 'hold evidence', '.008/.01/2*err/.003', EXE, 539, 'good = moved >= max(.008, error) and follow <= max(.01, 2*error) and stay > follow+.003', 'hand-set', 'held checkpoint'),
 ('GATE', 'release evidence', '.012/.01/2*err/.005', EXE, 561, 'good = (np.linalg.norm(hand_delta) >= .012 and stationary <= max(.01, 2*error)', 'hand-set', 'released checkpoint'),
 ('TERMINATE', 'observe-repeat key rounding', 'state round 3', EXE, 386, 'for t in answer["targets"]], "state": np.round(view.state, 3)})', 'hand-set', 'repeated_observation_without_changed_evidence'),
 ('TERMINATE', 'protocol-repeat key rounding', 'state round 2', EXE, 397, 'fingerprint = _signature({"state": np.round(view.state, 2),', 'hand-set', 'protocol_repair_exhausted_without_changed_state'),
 ('GATE', 'source binding dependency', 'anchor or grounding or contact', EXE, 57, 'return bool(segment.get("anchor") or segment.get("grounding") is not None', 'rule', 'blocks activation until the post-model frame is published (455)'),
 ('SCALE', 'HoldingActionAdapter max_rotation_rad', '.1 rad', EXE, 150, 'self.adapter = HoldingActionAdapter(max_rotation_rad=.1)', 'hand-set', 'fragment rotation command cap'),
 # ---- grounding
 ('VETO', 'crossview depth test', 'front if z-depth < -(.02+.02*max)', GRD, 107, 'if valid[0] and front[0]:', 'rule via GeometryConfig', 'contact_depth_crossview_conflict'),
 ('VETO', 'max_position_error_m', '40 mm', GRD, 24, 'max_position_error_m: float = .04', 'hand-set', 'contact_position_error_unresolved'),
 ('VETO', 'min_patch_spread_m / 2*error', '8 mm / 40 mm', GRD, 27, 'min_patch_spread_m: float = .008', 'hand-set', 'contact_depth_discontinuity (97)'),
 ('VETO', 'patch_radius_px / min_patch_samples', '2 px / 3', GRD, 25, 'patch_radius_px: int = 2', 'hand-set', 'contact_depth_patch_insufficient'),
 ('VETO', 'max_correction_m', '50 mm', GRD, 22, 'max_correction_m: float = .05', 'hand-set', 'contact_correction_exceeds_local_scope'),
 ('VETO', 'max_reference_motion_m', '50 mm', GRD, 23, 'max_reference_motion_m: float = .05', 'hand-set', 'contact_reference_changed'),
 ('VETO', 'tracking_radius_px', '35 px', GRD, 28, 'tracking_radius_px: int = 35', 'hand-set', 'pixel tracking window'),
 ('VETO', 'unchanged-appearance test', 'gray diff <= 2', GRD, 153, 'and np.any(local) and np.max(np.abs(old_gray[local].astype(float)-gray[local])) <= 2):', 'hand-set', 'reuse same ray'),
 ('VETO', 'flow back-projection / RANSAC / scale', '1.5 px / 2 px / .65-1.5', GRD, 166, 'good &= np.isfinite(moved[:, 0]).all(1) & (np.linalg.norm(back[:, 0]-features[:, 0], axis=1) < 1.5)', 'hand-set', 'correspondence vetoes (157-175)'),
 ('VETO', 'standoff range', '0-.20 m', GRD, 251, 'if not np.isfinite(standoff) or not 0 <= standoff <= .20:', 'hand-set', 'invalid_contact_standoff'),
 # ---- fragment primitive / action scale
 ('SCALE', 'TRANSLATION_SCALE_M', 'max(.05, env) = 0.10 here', ACT, 23, 'TRANSLATION_SCALE_M = max(0.05, USER_CHECK_TRANSIT_ACTION_M)', 'config (GPT_FIELD_USER_CHECK_TRANSIT_ACTION_M=0.10)', 'normalized action -> metres'),
 ('SCALE', 'ROTATION_SCALE_RAD', '.5 rad', ACT, 24, 'ROTATION_SCALE_RAD = 0.5', 'controller interface', 'normalized rotation -> rad'),
 ('SCALE', 'transit action_translation_m', '0.10 m (env)', FRG, 29, '"action_translation_m": USER_CHECK_TRANSIT_ACTION_M, "position_tolerance_m": .004,', 'config', 'per-step candidate cap before the filter'),
 ('SCALE', 'contact action_translation_m', '5 mm', FRG, 32, '"action_translation_m": .005, "position_tolerance_m": .002,', 'hand-set', 'contact profile step'),
 ('VETO', 'transit envelope', '.50 m / 1.2 rad', FRG, 28, '"transit": {"target_translation_m": .50, "target_rotation_rad": 1.2,', 'hand-set', 'target_envelope_rejected'),
 ('VETO', 'contact envelope', '.08 m / .5 rad', FRG, 31, '"contact": {"target_translation_m": .08, "target_rotation_rad": .5,', 'hand-set', 'target_envelope_rejected'),
 ('GATE', 'arrival tolerance transit', '4 mm / .06 rad', FRG, 30, '"rotation_tolerance_rad": .06},', 'hand-set', 'pose_arrived'),
 ('TERMINATE-seg', 'stall detector', '16 steps min, 12 window, .8 mm', FRG, 45, 'STALL_PROGRESS_M = .0008', 'hand-set', 'segment_stall handoff'),
 ('TERMINATE-seg', 'budgets', '120 / 240 steps', FRG, 25, 'MAX_SEGMENT_STEPS = 120', 'hand-set', 'segment/execution budget exhausted'),
 ('GATE', 'protocol max_steps', 'transit 120, contact 80, open 16, close 20', PRO, 132, 'candidate.update(gripper="keep", max_steps=120 if candidate["profile"] == "transit" else 80)', 'hand-set', 'primitive budgets'),
]

bad = 0
print('| role | parameter | value | file:line | origin | effect |')
print('|---|---|---|---|---|---|')
for role, name, value, f, line, literal, origin, effect in ROWS:
    text = open(f'{SRC}/{f}').read().splitlines()[line - 1]
    ok = literal in text
    bad += not ok
    print(f"| {role} | {name} | {value} | {f.split('/')[-1] if '/' not in f else f}:{line}{'' if ok else ' (LINE CHECK FAILED)'} | {origin} | {effect} |")
print(f'\nrows: {len(ROWS)}; line checks failed: {bad}')
roles = {}
for row in ROWS:
    roles[row[0]] = roles.get(row[0], 0) + 1
print('rows by role:', roles)
measured = [r[1] for r in ROWS if r[6].startswith('MEASURED')]
print('parameters with a documented measured source:', measured)
sys.exit(1 if bad else 0)
