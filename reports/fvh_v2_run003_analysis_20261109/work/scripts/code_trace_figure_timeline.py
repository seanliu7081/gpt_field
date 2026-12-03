#!/usr/bin/env python
"""code_trace: one figure - scene age at each dispatched control step against the two age thresholds,
with model requests and the four scene_expired events marked.  Single data series (no legend box);
colours: series slot-1 blue #2a78d6, neutral greys for thresholds/text, status red #e34948 only for the
labelled scene_expired events (dataviz skill reference palette, light surface #fcfcfb)."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RUN = '/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003'
OUT = '/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/figures/code_trace_scene_age_timeline.png'
TR = [json.loads(l) for l in open(f'{RUN}/trial/trace.jsonl')]
EV = [json.loads(l) for l in open(f'{RUN}/trial/foundation_vision_harness_V2/events.jsonl')]
acts = [r for r in TR if r['event'] == 'action']
# policy step at decision time = trace step - 1 (runner.py:211,230)
xs, ys = [], []
for r in acts:
    me = r['decision']['motion_evidence']
    if me:
        xs.append(r['step'] - 1); ys.append(me['scene_age_s'])
holds = [r['step'] - 1 for r in acts if r['decision']['primitive'] == 'observation_hold']
models = [(e['step'], e['latency_s'], e['ok']) for e in EV if e['event'] == 'model_request']
expired = [(6, 21.5), (49, 20.4), (59, 20.05), (61, 30.61)]   # from code_trace_terminal_chain.py

BLUE, GREY, INK, MUTED, RED, SURF = '#2a78d6', '#9a9890', '#0b0b0b', '#52514e', '#e34948', '#fcfcfb'
fig, ax = plt.subplots(figsize=(11, 4.6), dpi=150, facecolor=SURF)
ax.set_facecolor(SURF)
for side in ('top', 'right'):
    ax.spines[side].set_visible(False)
for side in ('left', 'bottom'):
    ax.spines[side].set_color(GREY)
ax.tick_params(colors=MUTED, labelsize=9)
ax.axhline(20, color=GREY, lw=1, ls='--'); ax.text(28, 20.4, 'unavailable_scene_s = 20 s (scene_expired)', color=MUTED, fontsize=8.5, va='bottom', ha='left')
ax.axhline(5, color=GREY, lw=1, ls='--'); ax.text(28, 5.4, 'stale_slow_s = 5 s (5 mm command cap)', color=MUTED, fontsize=8.5, va='bottom', ha='left')
ax.plot(xs, ys, color=BLUE, lw=2, marker='o', ms=4, mec=SURF, mew=.8)
rows = [0, 1, 2, 0, 0, 0]          # stagger the four early labels over three text rows
for i, (step, lat, ok) in enumerate(models):
    y = -2.9 - rows[i] * 2.3
    ax.annotate('', xy=(step, 0), xytext=(step, y + 0.3), arrowprops=dict(arrowstyle='-|>', color=INK, lw=1))
    ax.text(step + 0.4, y, f"#{i+1} {lat:.1f} s{'' if ok else ' (protocol repair)'}", color=INK, fontsize=7.5, ha='left', va='top')
offsets = {6: (0, 1.0, 'center', 'bottom'), 49: (0, 1.0, 'center', 'bottom'), 59: (0.6, -1.3, 'left', 'top'), 61: (0, 1.0, 'right', 'bottom')}
for step, age in expired:
    ax.scatter([step], [age], s=70, facecolor=SURF, edgecolor=RED, lw=1.8, zorder=5)
    dx, dy, ha, va = offsets[step]
    ax.text(step + dx, age + dy, f'scene_expired\n(step {step})', color=RED, fontsize=8, ha=ha, va=va)
ax.set_xlim(-1, 63); ax.set_ylim(-10.5, 34)
ax.set_yticks([0, 5, 10, 15, 20, 25, 30])
ax.set_xlabel('policy step index (events.jsonl step; trace step = this + 1)', color=MUTED, fontsize=9)
ax.set_ylabel('scene age at filter (s)', color=MUTED, fontsize=9)
ax.set_title('V2 run 003: scene age of every dispatched fragment command (51 steps), model requests and scene_expired events',
             color=INK, fontsize=10.5, loc='left')
ax.text(-0.5, 31.5, 'every dispatched step ran with age > 5 s; ages at the four scene_expired events exceed 20 s because the\n'
        'capture timestamp is the first submit() of the observation, so model latency (8.7-26.5 s) counts against the scene age',
        color=MUTED, fontsize=8.5, va='top')
fig.tight_layout()
fig.savefig(OUT, facecolor=SURF)
print('wrote', OUT, 'points', len(xs))
