"""Count candidate kinds across the 5 accepted plans (+ rejected draft) and check quaternion semantics."""
import json, numpy as np
recs=json.load(open("model_protocol_requests.json"))
cats={"grounded_move_to_pose_xyz_null":0,"metric_absolute_move_to_pose":0,"relative_move":0,"gripper":0,"wait":0}
rows=[]
for r in recs:
    a=r["output_json"]; accepted = r["result"]["status"]=="valid"
    for si,s in enumerate(a["segments"]):
        for ci,c in enumerate(s["candidates"]):
            if c["skill"] in ("open","close"): k="gripper"
            elif c["skill"]=="wait": k="wait"
            elif c["skill"]=="move_to_pose" and c["xyz_m"] is None and s["grounding"] is not None: k="grounded_move_to_pose_xyz_null"
            elif c["skill"]=="move_to_pose": k="metric_absolute_move_to_pose"
            else: k="relative_move"
            rows.append((r["n"],accepted,si+1,ci,k,c.get("xyz_m"),c.get("quaternion_wxyz"),c.get("profile"),s["checkpoint"],None if s["grounding"] is None else (s["grounding"]["pixel"],s["grounding"]["standoff_m"])))
            if accepted: cats[k]+=1
for row in rows: print(row)
print("accepted-plan candidate counts:",cats, "total",sum(cats.values()))
print("rejected draft (req2) candidates:",[row for row in rows if not row[1]])
# quaternion checks: current pose quaternion from request-1 robot_pose_wxyz[3:7]
cur=json.loads([p["text"] for p in recs[0]["input"][0]["parts"] if p["type"]=="input_text"][0])["robot_pose_wxyz"][3:7]
def ang(q1,q2):
    q1=np.asarray(q1,float); q2=np.asarray(q2,float); d=abs(float(np.dot(q1/np.linalg.norm(q1),q2/np.linalg.norm(q2)))); return 2*np.degrees(np.arccos(min(1,d)))
def hand_axes(q):
    w,x,y,z=np.asarray(q,float)/np.linalg.norm(q)
    R=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    return R[:,2], R[:,1]  # approach axis (hand z), jaw axis (hand y) in world
print("current pose quaternion (req1):",[round(v,4) for v in cur], " approach/jaw axes:",[np.round(v,3) for v in hand_axes(cur)])
for q in ([0,0.92388,0.38268,0],[0,0.707107,0.707107,0],[0,-0.92388,-0.38268,0],[0,-0.707107,-0.707107,0]):
    ap,jaw=hand_axes(q); print(f"q={q}: angle from current={ang(cur,q):.1f} deg; approach axis(world)={np.round(ap,3)} jaw axis(world)={np.round(jaw,3)}; same rotation as negated: {ang(q,[-v for v in q]):.1f} deg")
