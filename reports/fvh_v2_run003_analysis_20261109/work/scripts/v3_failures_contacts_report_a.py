"""Report part A (summary, method, sections 1-2). Imported by v3_failures_contacts_report.py."""
import json, os
RES = '/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results'
T = json.load(open(RES + '/v3_failures_contacts_tables.json'))
S = json.load(open(RES + '/v3_failures_contacts_summary.json'))
C = S['coverage']
tot_s = C['samples_total']; tot_e = C['episodes_total']
pct = lambda a, b: '%.0f%%' % (100.0 * a / b)

PART_A = '''# V3 runs: what went physically wrong, and which general mechanisms are missing

Slice `v3_failures_contacts`, 2026-11-11. Read-only analysis of the 15 saved V3 runs (revisions r1–r4): `trial/trace.jsonl`, the harness `events.jsonl`, the truth files, the initial-state vectors and each run's frozen source. No simulator, model call or GPU. Every number below comes from the scripts listed in §8; "physical" always means the evaluator's record (contact monitor, truth files, robot state), "belief" means what the model or harness stated.

## Findings

1. **Forbidden contact happens where the transit router is not looking.** The ''' + format(tot_s, ',') + ''' forbidden samples are ''' + str(tot_e) + ''' contact episodes in 12 of the 15 runs. ''' + pct(C['unrouted_samples'], tot_s) + ''' of the samples and ''' + str(C['unrouted_episodes']) + ''' of the ''' + str(tot_e) + ''' episodes (''' + pct(C['unrouted_episodes'], tot_e) + ''') began in steps the router never checks: contact-profile motion, gripper open/close and model-call holds. Without the two user-stopped runs it is 95% of samples and 15 of 18 episodes. The other 6 episodes began during transit, and in none of them was the grip-site path the thing in contact (a held mug against the can, a released pot brushed by a finger, fingers on the table, the palm on a fallen pot).
2. **The added obstacles were almost never the problem.** The bottle was not touched in any of the 5 T08 runs. The can was touched in 4 of the 9 T04 runs (4, 13, 41 and 1,023 samples), every time by the white mug at grasp time: the closing fingers or a misaligned descent pushed the mug into the can that stands next to it. No carried mug hit the can.
3. **The four T04 raw failures are one failure: off-centre placement.** Across all 18 mug placements the mug origin ended 2.8–54.3 mm from the plate centre (median 22.5 mm); 6 are beyond LIBERO's 30 mm limit and 2 more are within 1.1 mm of it. The cause is where the model aimed (median 27.0 mm off), not the controller (grip-site error at release: median 2.2 mm). The aim is biased by −20 mm along world x, the external camera's depth axis, and the DA3 plate points handed to the model were biased the same way (−28 mm in x on average, 16 measurements).
4. **t04_006 failed because the model re-measured the plates mid-run and trusted the answer.** With the white mug in hand it asked DA3 for both plates again; the two points were 43.7 and 61.3 mm off in x (DA3's per-call metric scale had moved from 0.879 to 0.995). It aimed there. The white mug ended 36.6 mm off-centre, the yellow one 54.3 mm off, tilted 23° and resting on the plate rim and the table. The model then declared finish although its wrist image shows the mug hanging over the rim.
5. **T08 lost the first pot in 2 of the 4 runs that carried pot 2, and the harness did not notice.** Both losses came at the end of a 0.5 m/s carry while the gripper command stayed closed. The executor only watches for the finger gap *rising*, so the carry and the "placement" descent continued with an empty hand. t08_001's success was luck: the pot fell about 0.17 m and landed upright on the stove. In t08_002 the model moved a correctly positioned pot 70 mm onto another part of the stove and it toppled on release.
6. **Recovery from a fallen object never worked.** The two stopped runs spent 32 calls and 706 s of model time trying to re-grasp a pot lying on the stove; both closures were empty. These attempts produced 16,009 of the ''' + format(tot_s, ',') + ''' forbidden samples (64%).
7. **98 of the 259 model calls (38%), and 1,275 of 4,415 s of model time (29%), directly followed a stall, an exhausted gripper budget or a route refusal.** Half of the 56 stalls had no contact at all: the arm had overshot and was still moving back at 1.1–3.8 mm per step when the rule fired. The other half were real touch-downs that the harness could only find by pressing for a median of 17.5 actions. 30 of 31 releases ran out of the 16-step open budget, because the completion rule needs 19 steps. In all 10 route refusals the grip site was outside the model's own obstacle box.
8. **Grasping itself was mostly reliable; holding was not monitored.** 29 of 33 closures grasped the object, 3 closed on nothing (2 of them on a fallen pot), and 2 grasped pots were lost in the carry. In 11 of the 29 grasps the finger gap crept by 1 mm or more while the object was held; both losses are in that group.
9. **The plan already contains most of the missing mechanisms; five points are not stated explicitly** (§5): a measured check of where the released object ended relative to the target, the in-hand offset as the placement reference, a carry speed limit that depends on holding an object, gripper budgets and the release predicate derived from the measured finger curve, and the object's own displacement during closure.

## 0. Method, definitions, and limits of the saved data

**Samples and episodes.** The contact monitor checks every physics substep and the end of each action (about 26 checks per action) and counts one *sample* per contact point per check (`agent_speedup_v2_contacts.py:257-302`). An *episode* is a maximal run of actions that adds samples for the same pair, with gaps of 6 actions or fewer merged. This is the plan's definition (`plan/INTEGRATED_PLAN.md:1108`). A pair is the contact class plus the robot part (palm, finger body) and the object owner, or the two object owners. With no gap merging the 30 episodes are 38 contiguous runs.

**Action numbers** are the `step` field of `trace.jsonl` (1-based). The monitor's `action_index` is one less.

**Where the samples come from.** Each trace row stores the cumulative counters and per-pair points (`/evaluator/collision/counts`, `/evaluator/collision/pairs_by_class`); I difference consecutive rows. The per-pair differences sum to the forbidden counter in every row of every run, and the final values equal `trial/terminal_evaluator_status.json`.

**Step kinds.** Each action belongs to one of: *transit* (transit-profile motion, the only kind the box router sees, `agent_speedup_v2_user_check_fragments.py:293`), *contact-profile motion*, *gripper action* (`set_gripper`), or *hold* (the single action issued while a `measure` round trip is pending). The profile comes from the `candidate_activated` events.

**Phases** are assigned per executed segment from the gripper command and the executed displacement, by one rule for all runs (documented in `scripts/v3_failures_contacts_phases.py`): after a close, vertical moves before the first long horizontal transit are *lift*, the long transits are *carry*, later downward or contact-profile moves are *placement descent*; with an open gripper, the upward moves after a release are *retreat*, vertical-dominant descents are *descent to grasp* (including aborted and retried attempts), everything else is *approach*. "Long" means a transit with more than 30 mm of horizontal travel; this threshold is my labelling convention, not harness code.

**What the evaluator calls forbidden** (`agent_speedup_v2_contacts.py:20-29, 208-240`): any robot part on the scene; the palm or an arm link on a goal object or on an object the fingers touched within the last 50 substeps; any robot part on another movable object; and a finger-touched object against other geometry when the contact normal is more than 35° from vertical, or the contact lies outside the goal region of the fixture, or the object rests on a non-goal object. A released object stops being recorded about 2 actions after the fingers leave it.

**Limits.**
- Object poses are saved only at reset (the state vector in `inputs/*.npy`) and at the end (`trial/truth_terminal.json`, `trial/truth_after_same_gripper_hold.json`). Anything about object motion in between is inferred from robot state, finger gap and contact counters, and is marked as such.
- Contact normals and positions are not saved per sample. I cannot tell whether a pot-on-burner or mug-on-plate forbidden sample is a side impact or an off-region rest. UNVERIFIED.
- Plate centres are taken from the reset state vector. Comparing with the truth distances, the plates moved by at most 3.8 mm (median 0.8 mm).
- The H1 reference numbers in the brief were not re-derived here.

## 1. Contact episodes

### 1.1 Episodes by run and class

''' + T['per_run_class'] + '''

Cells are episodes / samples. "Held/touched object vs support or fixture" is the evaluator's `manipulated_object_scene` class against a plate, the stove or the basket.

By sample count the classes rank: object against support or fixture 73.4%, palm on object 17.7%, fingers on table 4.6%, held object against the can 4.3%. By episode count: 16, 7, 3 and 4. The sample ranking is dominated by two runs: t08_002 and t08_003 hold 18,424 of the 25,144 samples (73%) in 12 of the 30 episodes.

### 1.2 All 30 episodes

''' + T['episodes'] + '''

"Boxes in map" is the number of obstacle boxes in the model's shared map when the episode began. In r1 the model supplied none in the three T04 runs, t08_001 and t07_001, and one in t08_004; from r2 on there were 3 or 4.

### 1.3 How much of this the transit router could have seen

| | Samples | Share | Episodes by onset | Share |
|---|---:|---:|---:|---:|
| Contact-profile motion | ''' + format(C['samples_by_kind']['contact_motion'], ',') + ''' | ''' + pct(C['samples_by_kind']['contact_motion'], tot_s) + ''' | ''' + str(C['episodes_by_onset_kind']['contact_motion']) + ''' | ''' + pct(C['episodes_by_onset_kind']['contact_motion'], tot_e) + ''' |
| Gripper open/close | ''' + format(C['samples_by_kind']['gripper'], ',') + ''' | ''' + pct(C['samples_by_kind']['gripper'], tot_s) + ''' | ''' + str(C['episodes_by_onset_kind']['gripper']) + ''' | ''' + pct(C['episodes_by_onset_kind']['gripper'], tot_e) + ''' |
| Hold during a model round trip | ''' + str(C['samples_by_kind']['hold']) + ''' | ''' + '%.1f%%' % (100.0 * C['samples_by_kind']['hold'] / tot_s) + ''' | 0 | 0% |
| **Never checked by the router** | **''' + format(C['unrouted_samples'], ',') + '''** | **''' + pct(C['unrouted_samples'], tot_s) + '''** | **''' + str(C['unrouted_episodes']) + '''** | **''' + pct(C['unrouted_episodes'], tot_e) + '''** |
| Transit, map had boxes | ''' + format(C['transit_samples_by_boxes'].get('transit, boxes>0', 0), ',') + ''' | ''' + pct(C['transit_samples_by_boxes'].get('transit, boxes>0', 0), tot_s) + ''' | ''' + str(C['transit_onset_episodes_by_boxes'].get('transit, boxes>0', 0)) + ''' | ''' + pct(C['transit_onset_episodes_by_boxes'].get('transit, boxes>0', 0), tot_e) + ''' |
| Transit, map empty | ''' + str(C['transit_samples_by_boxes'].get('transit, no boxes', 0)) + ''' | ''' + '%.0f%%' % (100.0 * C['transit_samples_by_boxes'].get('transit, no boxes', 0) / tot_s) + ''' | ''' + str(C['transit_onset_episodes_by_boxes'].get('transit, no boxes', 0)) + ''' | ''' + pct(C['transit_onset_episodes_by_boxes'].get('transit, no boxes', 0), tot_e) + ''' |

By phase at onset: descent to grasp 12 episodes, placement descent 7, close 3, release 3, retreat 2, approach 2, lift 1. No episode began during a carry.

The 4,035 transit samples with a non-empty map are not a router success or failure either. 3,329 of them are one transit-profile descent in t08_003 (actions 312–426) that pressed open fingers onto the fallen pot for 107 actions before the stall rule fired; the rest are fingers pressed into the table (554, t08_002), the palm on the fallen pot, and the first lift steps of a mug that was already touching the can. The router checks the grip-site point against the model's boxes (`agent_speedup_v2_user_check_routing.py:103`, scope string `model_supplied_boxes_and_grip_site_path`). None of these contacts involved the grip-site point crossing a box.

### 1.4 What each class is

- **Palm on object (7 episodes, 3 runs).** The hand body reaches the object before the fingers are in place. t04_006: the palm sat on the yellow mug for 20 actions of a descent to grasp. t07_001: the palm met the basket rim in both placements and stayed there through the release. t08_002: four episodes on the fallen pot during recovery.
- **Fingers on table (3 episodes).** t07_001: descending onto the flat cream-cheese box pushed both finger bodies into the table for 12 actions. t08_002: a transit descent beside the fallen pot pressed the fingers into the table and squeezed the gap from 79.9 to 67.6 mm.
- **Held object against the can (4 episodes, T04 only).** The white mug stands about 89 mm centre-to-centre from the can at reset. In t04_003 and t04_005 the closing fingers pushed it into the can (8 and 1,008 samples during closure, then 5 and 15 in the first lift steps); in t04_004 open fingers pushed it during a misaligned descent; in t04_008 it brushed the can in the first two lift steps.
- **Object against support or fixture (16 episodes).** Four different things share this class:
  - 5 short episodes at placement or release in the three successful T08 runs (53–655 samples, 2–12 actions): the pot touches the burner while a finger still touches the pot. Whether these are tilted touch-downs or contacts outside the cook region is UNVERIFIED.
  - 2 episodes of 18 and 24 samples where the yellow mug met the right plate during the placement descent (t04_009, t04_006).
  - 2 episodes in t07_001 while the soup can was released against the basket wall.
  - 7 episodes in t08_002 and t08_003 where a pot lying on the stove was pushed by open fingers (15,713 samples), plus the placement and topple of the first pot in t08_002 (2,415).

## 2. Failure anatomy

### 2a. t04_006 (r1): finished with raw, strict and strict-after-hold all false

**Physical state at finish** (`trial/truth_terminal.json`, `/atoms/0` and `/atoms/1`; unchanged after the 10-step hold):

| Mug | Origin to plate centre | Tilt | Supports | Raw `on` | Strict |
|---|---:|---:|---|---|---|
| White, on left plate | 36.65 mm | 13.0° | plate only | false (xy) | true |
| Yellow, at right plate | 54.29 mm | 23.3° | plate rim (`plate_2_g2`, `g3`) and table (`living_room_table:geom_10`) | false (xy and z) | false: centre of mass 4.8 mm outside the plate footprint, not supported only by the plate |

Both mugs were released and at rest; the gripper was open and clear.

**What the model believed** (finish reason, `events.jsonl` last `model_plan`): "The white mug is upright on the left plate, and the yellow-and-white mug is upright on the right plate with the open gripper withdrawn clear."

**What evidence it had.**
- Its own metric estimate of the plates. At action 165, holding the white mug, it requested two DA3 points, `left_plate_surface` and `right_plate_surface`. They came back with status `uncertain` at x = −0.0482 and −0.0559 m, which is 43.7 and 61.3 mm from the true plate centres in x, and 32–42 mm below the surface the mugs rest on. The same plates measured at action 0 were 33.1 and 22.5 mm off in x. The tool's `depth_scale_to_metres` was 0.879 at action 0 and 0.995 at action 165 (`events.jsonl`, `tool_result`, `/result/backend_provenance/depth_estimator/alignment`). The model then wrote "the left plate is clear, with its surface near z=0.413 m" and placed the grip site at x = −0.050, later −0.047, and −0.051 for the right plate.
- The terminal RGB pair. In the wrist image (`terminal_wrist.png`) the yellow mug is tilted and hangs over the plate rim, with most of the plate empty beside it. In the external image both plates are cut by the image border. So the evidence contradicted the finish claim; the model did not use it.
- No harness signal about support, tilt or centring exists. Arrival and stall feedback describe the hand only.

**How the yellow mug got there** (trace actions 363–563):
1. Descent to grasp, contact profile, target z = 0.503. From action 385 the palm was on the mug (1,040 samples to action 405). The descent stopped 3.8 mm short and was reported as a stall at action 396. The model's reading: "The open fingers are aligned around the exposed yellow handle; closing ... will test whether it is securely grasped."
2. Closure, actions 397–408. Finger 1 touched the mug at action 399 and pushed it alone for 5 actions, while the gap closed from about 75 to 33 mm, before finger 2 touched at action 404. That is roughly 21 mm of drag along the jaw axis. The gap settled at 26.4 mm, against 18.3–19.3 mm for the same handle grasp in three other runs.
3. Lift and carry. The gap crept from 26.4 to 18.5 mm: the mug moved in the hand. The object's final offset from the grip site differs from its offset before closure by 22.9 mm, all of it along the jaw axis.
4. Placement descent. Support contact began at action 517; 24 forbidden mug-on-plate samples at 523–524; stall at action 536 with 2.2 mm residual. The model released "at placement height".

So three things stacked: a 34 mm aim error from the DA3 point, a 23 mm displacement of the mug in the hand that nothing measured, and a finish check that passed a visibly bad placement.

### 2b. Off-centre placements, and the placement error of all T04 runs

**The three runs asked about** (raw false, strict true):

| Run | Mug beyond 30 mm | Distance (truth) | Aim error | Grip-site error at release (xy) | Object shift | Did the model mention centring? |
|---|---|---:|---:|---:|---:|---|
| t04_005 (r3) | white | 33.8 mm | 29.9 mm | 0.6 mm | 4.8 mm | no |
| t04_005 (r3) | yellow | 30.4 mm | 34.5 mm | 5.8 mm | 10.1 mm | no |
| t04_007 (r3) | white | 34.3 mm | 25.9 mm | 2.2 mm | 11.1 mm | no; for the yellow mug it did ("offset from its center; a small lateral correction"), and that mug ended 13.2 mm off |
| t04_009 (r2) | yellow | 38.3 mm | 30.4 mm | 4.9 mm | 12.3 mm | no |

**All 18 placements:**

''' + T['placements'] + '''

How to read the columns. All are horizontal (xy).
- *Aim error* = (model's last placement target for the grip site) + (object origin minus grip site just before closure) − (plate centre). It is where the mug origin would have landed if the mug had stayed fixed in the hand and the hand had reached its target.
- *Grip-site error* = hand position at the last closed action minus that target.
- *Object shift* = (object origin minus grip site at rest) − (the same before closure). It lumps together the drag during closure, any slip during the carry and the settling at release; "along jaw" is its component along the finger axis.
- The three add up to the final offset exactly (largest residual 0.1 mm). The hand yaw at release equalled the yaw at grasp in all 18 (difference at most 0.2°).

**Distribution** (truth `xy_dist_mm`):

| | n | min | median | mean | max | beyond 30 mm |
|---|---:|---:|---:|---:|---:|---:|
| White mug | 9 | 2.8 | 21.2 | 21.9 | 36.6 | 3 |
| Yellow mug | 9 | 13.2 | 23.1 | 27.2 | 54.3 | 3 |
| Both | 18 | 2.8 | 22.5 | 24.6 (sd 12.5) | 54.3 | 6 |

Two of the passing placements are at 28.91 and 28.93 mm. With a spread like this, a raw pass on T04 is close to a coin flip per mug: 4 of 9 runs failed raw, each because at least one mug was beyond 30 mm.

**Where the error comes from.**

| Component | Mean vector (x, y) mm | Spread, sd (x, y) mm | Median size mm |
|---|---|---|---:|
| Final offset | (−21.1, +1.0) | (16.3, 9.6) | 22.5 |
| Aim error | (−20.1, −1.4) | (15.6, 10.2) | 27.0 |
| Object shift | (−2.9, +2.6) | (9.4, 6.7) | 10.6 |
| Grip-site error | (+1.9, −0.2) | (1.8, 3.0) | 2.2 |

- The dominant term is a systematic aim bias of about −20 mm in world x. The final x offset correlates with the aim x error at r = 0.81 (n = 18).
- World x is the viewing depth of the external camera (camera at x = +0.61 m looking towards −x and down). The DA3 plate points or surface centres that the model received at action 0 were off by −28.1 mm in x on average (range −33.1 to −22.5, 16 measurements in 8 runs), by 5.1 mm in |y|, and lay at z = 0.427–0.431 m while the mugs rest on the plates with their lowest point at 0.444–0.445 m. A depth over-estimate of about 30 mm along the viewing ray produces exactly this pair of errors. All 16 were returned with status `uncertain`.
- The one placement with a 1.4 mm aim error (t04_008, white mug) is from the only run that asked for plate *masks* instead of plate depth at the start.
- The controller is not the problem: the hand was within 0.4–7.3 mm of the commanded xy.
- The object shift is mostly along the jaw axis (median 6.4 mm along, 3.2 mm across). An estimate of the drag during closure, taken from the actions in which only one finger touched, correlates with it at r = 0.56 (n = 18). The estimate is coarse, one action is about 5 mm of finger travel. How the shift divides between closure, carry and release is otherwise UNVERIFIED.

**Did the model have any signal about centring?** Only its own reading of the RGB pair and the DA3 points above. Both plates are cut by the border of the external image, as the model itself wrote ("edge-clipped plates", "partly cropped plates"). Nothing in the feedback describes the object relative to the target, and the instructions ask only for "visible task relations". In the placement decisions of the three failed runs the model mentions centring once, for the one mug that then passed.

### 2c. t08_002 and t08_003 (r3, user-stopped)

**t08_002** (1,278 actions, 1,041 s, 28 calls):

| Actions | What happened (physical record) | Model's statement |
|---|---|---|
| 188–261 | Pot 1 (far pot) grasped by the handle, gap 14.3 mm, lifted and carried without slip (gap 14.1 mm throughout). At action 261 its implied origin was 16 mm from where pot 1 rests in the three successful runs. | "slightly forward of the rear burner; shifting it rearward ... will align its base" |
| 262–344 | Contact-profile shift of −70 mm in x, then a 30 mm descent that stopped after 27 mm. First pot-on-stove sample at action 329, on stove geom `flat_stove_1_g19`; every successful run has `collision_burner` only. Implied pot origin 76 mm from the successful rest position and about 25 mm above the rest height. | "lowering has stopped at contact; release it" |
| 345–418 | Release (budget exhausted at 16 steps), contact-profile retreat. Pot-on-stove samples continue for 24 actions into the retreat: 2,415 in this episode. | "the rear pot is tilted beside the hand", then "lying on its side across the stove" |
| 419–1278 | 20 calls of recovery: 7 stalls, 1 empty close (gap 2.0 mm, action 870), 1 route refusal, open fingers and palm pressing on the pot (11,397 samples), fingers pressed into the table (575). | repeated handle measurements, all `uncertain` |

State at the stop: pot 1 on its side on the stove (tilt 90°; LIBERO's `on` is true for it, the strict check fails on orientation), pot 2 untouched on the table, gripper open around the pot's waist, a close command withheld.

Where the 13,812 samples came from: pot against stove 11,601 (6 episodes), palm on pot 1,636 (4), fingers on table 575 (1). By time: 2,415 during placement, release and topple, 11,397 (83%) during recovery.

**t08_003** (935 actions, 489 s, 20 calls):

| Actions | What happened (physical record) | Model's statement |
|---|---|---|
| 126–219 | Pot 2 (near pot) grasped, gap 15.7 mm; route refusal at the first lift; contact-profile lift, then transit lift. | "risen with the closed fingers and remains upright" |
| 220–249 | Transit carry of 316 mm, peak 25.8 mm/step. Two-finger contact ended after action 240, when the hand had almost stopped; gap 14.6 → 2.0 mm. Implied drop about 0.19 m. | none; the batch continued |
| 250–260 | "Placement" descent of 113 mm with an empty, closed gripper. | at the checkpoint: "slipped from the closed jaws and is lying sideways across the stove" |
| 261–611 | Recovery: a transit descent pressed open fingers on the pot for 107 actions before stalling; 1 empty close (gap 1.9 mm). All 4,612 samples are here, one episode, pot 2 against the burner. | "The first pot remains on the stove rather than in the closed fingers" |
| 612–935 | Abandoned pot 2; grasped pot 1 (gap 14.5 mm) and lifted it 74 mm. | "visibly suspended upright by its handle" |

State at the stop: pot 2 on its side on the stove (raw `on` true, strict false), pot 1 in the gripper about 65 mm above the counter, the carry command withheld.

Two observations that matter beyond these runs. First, LIBERO's `on` for T08 does not look at orientation: a pot lying on the stove counts. Second, both recoveries failed the same way: the approach was planned to a point on the handle, and the fingers or palm met the pot body first.

### 2d. The slip in t08_001, and slips in later T08 runs

''' + T['t08_carries'] + '''

- **t08_001.** The gap was already creeping during the two lifts (17.29 → 16.37 mm). In the carry it went 16.01, 15.95, 15.89 mm at actions 194–196, then 13.64, 8.74, 5.80, 4.13 mm at 197–200, while the hand slowed from 26.0 to 8.4 mm/step. Finger-contact samples halved at action 197 and were zero from 198. The gripper command stayed closed for 23 more actions, through the rest of the carry and an 126 mm descent. The pot landed upright on the stove (truth tilt 0.0°) about 0.17 m below where it left the hand; that height is implied from the hand height and the grasp offset, the fall itself is not recorded. The model's next statement: "The first pot is upright on the stove and no longer held."
- **Later runs.** Pot 2 was carried in four runs and lost in two (t08_001, t08_003). In the two where it stayed (t08_004, t08_005) the gap still crept by 2.2 and 1.0 mm before settling at 14.1–14.2 mm. Pot 1 was carried four times and never lost; its gap changed by 0.1–1.1 mm.
- All eight carries ran at the same peak speed (25.8–26.4 mm/step, about 0.52 m/s) and the same peak deceleration (4.5–5.0 mm/step², about 1.9 m/s²). The initial gap does not separate lost from kept (lost at 17.3 and 15.7 mm, kept at 16.4 and 15.1 mm). Why pot 2 is the one that slips is UNVERIFIED; there is no force or object-pose record.
- **The executor could not have reacted.** While a close is held it only tests for the gap rising 6 mm above its minimum for 3 samples (`agent_speedup_v2_user_check_fragments.py:41-42, 371-382`). A gap that collapses from 16 to 2 mm passes that test.

### 2e. t07_001: palm on basket, fingers on table

- **Palm on basket**, two episodes, 845 and 933 samples (actions 176–203 and 469–497). In both placements the contact-profile descent into the basket stopped with the palm on the basket rim (`basket_1_g2`, `g5`), 23.1 and 20.5 mm above the commanded depth. The model read the stall as arrival ("downward motion has stalled; release it here") and opened the gripper with the palm still pressing (424 and 426 samples during the two releases). The soup can was therefore dropped rather than set down; it ended lying on its side (tilt 90°) with the cream-cheese box on top of it. The task predicate (`in` the basket) is satisfied either way.
- **Soup can against the basket wall**, 588 and 112 samples during that release and the first retreat steps.
- **Fingers on table**, 583 samples (actions 307–318): the descent onto the cream-cheese box pushed both finger bodies into the table and stalled 7.7 mm short; the model closed at that height and the grasp held.
- The map had no boxes in this run, and all of these contacts are in contact-profile or gripper steps anyway.
'''
