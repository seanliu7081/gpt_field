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
