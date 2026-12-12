#!/usr/bin/env python3
"""Smoke test: offboard arm, climb 3 m, hover, land (velocity setpoints only)."""
import sys, time, os
sys.path.insert(0, os.path.dirname(__file__))
from mav import MavLink
L = MavLink()
print("heartbeat from PX4 sys", L.m.target_system, flush=True)
L.set_params(); L.request_streams()
time.sleep(4)   # let EKF settle
print("engaged:", L.engage(), flush=True)
t0 = time.time()
while time.time() - t0 < 12:
    vd = -1.5 if time.time() - t0 < 6 else 0.0
    L.velocity(0, 0, vd); time.sleep(0.05)
    if int((time.time()-t0)*20) % 20 == 0:
        q = L.state.get("LOCAL_POSITION_NED"); age = time.time() - L.state.get("LOCAL_POSITION_NED_t", 0)
        print(f"t={time.time()-t0:4.1f} z={q.z if q else None} vz={q.vz if q else None} age={age:.2f}s armed={L.state.get('armed')} mode={(L.state.get('custom_mode',0)>>16)&0xFF}", flush=True)
p = L.state.get("LOCAL_POSITION_NED"); a = L.state.get("ATTITUDE")
print("pos NED", (round(p.x, 2), round(p.y, 2), round(p.z, 2)) if p else None, "yaw", round(a.yaw, 2) if a else None, flush=True)
t0 = time.time()
while time.time() - t0 < 6:
    L.velocity(0, 0, 1.0); time.sleep(0.05)
L.arm(False); L.close(); os._exit(0)
