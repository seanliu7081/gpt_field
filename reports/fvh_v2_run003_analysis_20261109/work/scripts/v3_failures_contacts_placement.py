"""T04 placement-error decomposition for every mug placement (9 runs x 2 mugs).

Physical record: truth_terminal.json (object origin, xy_dist_mm, tilt), initial-state vector (object/plate xy at reset),
trace (grip-site pose at closure end and at the open command). Model side: last motion target before the open.
"""
import json, os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_failures_contacts_common import *
from v3_failures_contacts_phases import load_build, label

def rotvec_to_R(rv):
    rv = np.asarray(rv, float); th = np.linalg.norm(rv)
    if th < 1e-12:
        return np.eye(3)
    k = rv / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K

def jaw_yaw(rv):
    R = rotvec_to_R(rv)
    y = R[:, 1]          # hand y axis = jaw axis (geometry.gripper.jaw_axis_hand = [0,1,0])
    return math.atan2(y[1], y[0]), R

def main():
  T04 = [k for k in RUNS if RUNS[k][2] == 'T04']
  OBJ = {'porcelain_mug_1': ('plate_1', 1, 4), 'white_yellow_mug_1': ('plate_2', 3, 5)}   # index in init-state object block
  out = []
  for key in T04:
      d = run_dir(key)
      init = np.load([os.path.join(d, 'inputs', f) for f in os.listdir(os.path.join(d, 'inputs')) if f.endswith('.npy')][0])
      q = init[10:10 + 42].reshape(6, 7)
      truth = jload(os.path.join(d, 'trial', 'truth_terminal.json'))
      b = label(load_build(key))
      steps = b['steps']; by_step = {s['step']: s for s in steps}; segs = b['segments']
      grasps = jload(os.path.join(RES, 'v3_failures_contacts_grasps.json'))['periods'][key]
      for atom in truth['atoms']:
          obj = atom['atom'][1]; plate, oi, pi = OBJ[obj]
          O0 = q[oi, :2]; P = q[pi, :2]
          Ot = np.array(atom['numbers']['origin'][:2])
          # last closed period that grasped this object
          per = [g for g in grasps if g['grasped_object'] == obj]
          g = per[-1]
          ce = g['close_end_step']; hi = g['closed_steps'][1]
          Gc = np.array(by_step[ce]['pos1'][:2]); zc = by_step[ce]['pos1'][2]
          # release: first step with open command after the closed period
          ro = hi + 1
          Go = np.array(by_step[hi]['pos1'][:2]); zo = by_step[hi]['pos1'][2]
          yaw_c, Rc = jaw_yaw(by_step[ce]['rot1']); yaw_o, Ro = jaw_yaw(by_step[hi]['rot1'])
          dyaw = math.atan2(math.sin(yaw_o - yaw_c), math.cos(yaw_o - yaw_c))
          Rz = np.array([[math.cos(dyaw), -math.sin(dyaw)], [math.sin(dyaw), math.cos(dyaw)]])
          d_g = O0 - Gc
          d_r = Ot - Go
          shift = d_r - Rz @ d_g
          jaw_xy = Rc[:2, 1] / (np.linalg.norm(Rc[:2, 1]) + 1e-12)
          shift_along_jaw = float(np.dot(shift, jaw_xy)); shift_perp = float(np.linalg.norm(shift - shift_along_jaw * jaw_xy))
          # model target: last motion segment before the release
          mot = [sg for sg in segs if sg['skill'] != 'set_gripper' and sg['n_actions'] > 0 and sg['last_step'] <= hi and sg['first_step'] > ce]
          T = np.array((mot[-1].get('resolved_target_xyz') or mot[-1]['target_xyz'])[:2]); Tz = (mot[-1].get('resolved_target_xyz') or mot[-1]['target_xyz'])[2]
          exec_err = Go - T
          aim_err = (T + Rz @ d_g) - P
          final = Ot - P
          # hand tilt from vertical at release (approach axis vs -z)
          tilt_hand = math.degrees(math.acos(max(-1, min(1, -Ro[2, 2]))))
          # finger/palm contact with this object before closure began (pushes)
          cl_first = segs[g['closure_segments'][0]]['first_step']
          pre_touch = sum(by_step[st]['finger_sides'].get(obj, {}).get('f1', 0) + by_step[st]['finger_sides'].get(obj, {}).get('f2', 0) for st in range(max(1, cl_first - 60), cl_first))
          pre_palm = 0
          for st in range(max(1, cl_first - 60), ce + 1):
              for pair, dp in by_step[st]['pairs'].get('robot_nonfinger_manipulated_object', []):
                  if any(obj in x for x in pair):
                      pre_palm += dp
          # after release: any contact with the object by fingers during retreat
          post_touch = 0
          for st in range(hi + 1, min(len(steps), hi + 80) + 1):
              if st in by_step:
                  fs = by_step[st]['finger_sides'].get(obj, {})
                  post_touch += fs.get('f1', 0) + fs.get('f2', 0)
          rec = {'run': key, 'rev': b['rev'], 'object': obj, 'plate': plate,
                 'truth_xy_dist_mm': atom['libero']['xy_dist_mm'], 'raw': atom['raw'], 'strict': atom['strict'], 'tilt_deg': atom['numbers']['tilt_deg'],
                 'other_supports': atom['numbers'].get('other_supports'),
                 'final_err_vs_init_plate_mm': [round(x * 1e3, 1) for x in final], 'final_err_norm_mm': round(float(np.linalg.norm(final)) * 1e3, 1),
                 'plate_moved_estimate_mm': round(abs(float(np.linalg.norm(final)) * 1e3 - atom['libero']['xy_dist_mm']), 1),
                 'model_target_xy': [round(float(x), 4) for x in T], 'model_target_z': round(float(Tz), 4),
                 'plate_centre_init_xy': [round(float(x), 4) for x in P], 'target_minus_plate_mm': [round(float(x) * 1e3, 1) for x in (T - P)],
                 'grip_at_release_xy': [round(float(x), 4) for x in Go], 'grip_site_error_at_release_mm': [round(float(x) * 1e3, 1) for x in exec_err],
                 'grip_site_error_norm_mm': round(float(np.linalg.norm(exec_err)) * 1e3, 1), 'release_z': round(float(zo), 4),
                 'grasp_offset_obj_minus_grip_mm': [round(float(x) * 1e3, 1) for x in d_g], 'grasp_offset_norm_mm': round(float(np.linalg.norm(d_g)) * 1e3, 1),
                 'release_offset_obj_minus_grip_mm': [round(float(x) * 1e3, 1) for x in d_r], 'release_offset_norm_mm': round(float(np.linalg.norm(d_r)) * 1e3, 1),
                 'hand_yaw_change_deg': round(math.degrees(dyaw), 1), 'hand_tilt_at_release_deg': round(tilt_hand, 1),
                 'object_shift_in_hand_or_on_release_mm': [round(float(x) * 1e3, 1) for x in shift], 'object_shift_norm_mm': round(float(np.linalg.norm(shift)) * 1e3, 1),
                 'shift_along_jaw_axis_mm': round(shift_along_jaw * 1e3, 1), 'shift_perp_to_jaw_mm': round(shift_perp * 1e3, 1), 'jaw_axis_xy': [round(float(x), 3) for x in jaw_xy],
                 'model_aim_error_mm': [round(float(x) * 1e3, 1) for x in aim_err], 'model_aim_error_norm_mm': round(float(np.linalg.norm(aim_err)) * 1e3, 1),
                 'gap_close_end_mm': g['gap_close_end_mm'], 'gap_at_release_mm': round(by_step[hi]['gap1'], 2), 'gap_creep_mm': g['gap_creep_mm'],
                 'finger_samples_on_object_60_steps_before_closure': pre_touch, 'palm_samples_on_object_before_or_during_closure': pre_palm,
                 'finger_samples_on_object_after_release': post_touch, 'release_step': hi + 1, 'close_end_step': ce}
          out.append(rec)
  json.dump(out, open(os.path.join(RES, 'v3_failures_contacts_placement.json'), 'w'), indent=1)
  print('run obj | truth_xy raw tilt | final(vs init plate) | aim err (T+grasp offset - plate) | grip err at release | shift in hand/on release | grasp off -> release off | yaw chg | gap close->rel | pre-touch f/palm, post')
  for r in out:
      print('%s %-19s | %5.1f %-5s %4.1f | %s %5.1f | %s %5.1f | %s %4.1f | %s %5.1f | %s -> %s | %5.1f | %5.2f->%5.2f | %d/%d, %d' % (
          r['run'], r['object'], r['truth_xy_dist_mm'], r['raw'], r['tilt_deg'], r['final_err_vs_init_plate_mm'], r['final_err_norm_mm'],
          r['model_aim_error_mm'], r['model_aim_error_norm_mm'], r['grip_site_error_at_release_mm'], r['grip_site_error_norm_mm'],
          r['object_shift_in_hand_or_on_release_mm'], r['object_shift_norm_mm'], r['grasp_offset_obj_minus_grip_mm'], r['release_offset_obj_minus_grip_mm'],
          r['hand_yaw_change_deg'], r['gap_close_end_mm'], r['gap_at_release_mm'], r['finger_samples_on_object_60_steps_before_closure'], r['palm_samples_on_object_before_or_during_closure'], r['finger_samples_on_object_after_release']))
  print()
  for obj in OBJ:
      xs = sorted(r['truth_xy_dist_mm'] for r in out if r['object'] == obj)
      print(obj, 'truth xy_dist mm sorted', xs, 'median', float(np.median(xs)), 'mean %.1f' % float(np.mean(xs)), '>30:', sum(1 for x in xs if x > 30), 'of', len(xs))
  allx = sorted(r['truth_xy_dist_mm'] for r in out)
  print('all 18', allx, 'median', float(np.median(allx)), 'mean %.1f' % float(np.mean(allx)), 'sd %.1f' % float(np.std(allx, ddof=1)), '>30 mm:', sum(1 for x in allx if x > 30), ' in 25-30:', sum(1 for x in allx if 25 < x <= 30))
  for nm in ('model_aim_error_norm_mm', 'grip_site_error_norm_mm', 'object_shift_norm_mm', 'plate_moved_estimate_mm'):
      v = [r[nm] for r in out]
      print(nm, 'median %.1f mean %.1f min %.1f max %.1f' % (float(np.median(v)), float(np.mean(v)), min(v), max(v)))


if __name__ == '__main__':
  main()
