#!/usr/bin/env python3
"""Grid-search EKF noise parameters on the validation flights (never test).

Objective: mean bearing error (capped at 30 deg) of the fused EKF over all
in-race val frames, a robust aggregate that rewards tracking the right gate.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from memory_eval import load, replay  # noqa: E402
from dronevision.gate_ekf import EKFParams  # noqa: E402
from dronevision.memory import CourseMemory  # noqa: E402

GRID = dict(q_bearing=[4.0, 25.0, 100.0], recall_inflate=[1.0, 2.0, 4.0], det_sigma_b_inner=[0.5, 1.0, 2.0])
_ctx = {}


def _init():
    tr, Etr = load("train", "data/memory")
    m = (tr.active_gate >= 0).to_numpy()
    _ctx["mem"] = CourseMemory(k=10).fit(Etr[m], tr.active_gate.to_numpy()[m],
                                         tr.gt_bearing.to_numpy()[m], tr.gt_range.to_numpy()[m])
    _ctx["val"] = load("val", "data/memory")


def score(kw):
    df, E = _ctx["val"]
    out = replay(df, E, _ctx["mem"], EKFParams(**kw))
    e = (out.ekf_fused_b - out.gt_b).abs().clip(upper=30)
    has = out[out.correct_cand >= 0]
    return kw, float(e.mean()), float((has.ekf_fused_used == has.correct_cand).mean())


if __name__ == "__main__":
    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    with ProcessPoolExecutor(9, initializer=_init) as ex:
        res = sorted(ex.map(score, combos), key=lambda r: r[1])
    for kw, s, sel in res[:6]:
        print(f"capped-mean={s:.3f} deg  correct-gate={sel:.3f}  {kw}")
    json.dump(res[0][0], open("data/memory/ekf_params_val.json", "w"), indent=1)
    print("saved best ->", "data/memory/ekf_params_val.json")
