#!/usr/bin/env python3
"""Generate a Gazebo (gz-sim) world that reproduces the AI-GP ground-truth course.

Input: a `gates.json` logged by the AI-GP simulator (6 gates, see P5.5).
Output: sim/gz/worlds/aigp_course.sdf and sim/gz/models/x500_race_cam/.

Conventions (validated on the logged flights, P5.5):
  * AI-GP world is Unreal-style: x forward, y RIGHT, z up (left-handed).
    Gazebo is ENU (right-handed), so  gz = (x, -y, z)  and yaw_gz = -yaw.
  * The logged gate z sits ~0.75 m above the centre of the opening (drones
    pass ~1 m below it; PnP fit dz = -0.73..-0.79 m), so the opening centre
    is placed at z - 0.75.
  * Gate: 2.7 m outer / 1.5 m inner square frame, saturated orange-red so
    the unchanged HSV detector fires; opening normal along the course.
  * Camera: 640x360, 90 deg horizontal FOV (fx = 320 px), 20 deg up-tilt,
    30 Hz -- the AI-GP spec (VADR-TS-003).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

GATE_OUTER, GATE_INNER, GATE_DEPTH = 2.7, 1.5, 0.15
GATE_Z_TO_CENTER = -0.75
ORANGE = "1.0 0.22 0.04 1"
ORANGE_EMISSIVE = "0.55 0.10 0.0 1"


def quat_to_yaw(qw, qx, qy, qz) -> float:
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def gate_model(i: int, x: float, y: float, z: float, yaw: float) -> str:
    bar = (GATE_OUTER - GATE_INNER) / 2.0          # 0.6 m frame width
    off = (GATE_INNER + bar) / 2.0                 # bar centre offset
    # local frame: opening normal along local x; bars in the local y-z plane
    bars = [("top", 0, 0, off, GATE_OUTER, bar), ("bottom", 0, 0, -off, GATE_OUTER, bar),
            ("left", 0, off, 0, bar, GATE_INNER), ("right", 0, -off, 0, bar, GATE_INNER)]
    links = []
    for name, bx, by, bz, sy, sz in bars:
        links.append(f"""
        <visual name="{name}">
          <pose>{bx} {by} {bz} 0 0 0</pose>
          <geometry><box><size>{GATE_DEPTH} {sy} {sz}</size></box></geometry>
          <material><ambient>{ORANGE}</ambient><diffuse>{ORANGE}</diffuse>
            <specular>0.1 0.1 0.1 1</specular><emissive>{ORANGE_EMISSIVE}</emissive></material>
        </visual>
        <collision name="{name}_col">
          <pose>{bx} {by} {bz} 0 0 0</pose>
          <geometry><box><size>{GATE_DEPTH} {sy} {sz}</size></box></geometry>
        </collision>""")
    # a dark post so the gate is not floating
    post_h = max(z - bar - GATE_INNER / 2 - GROUND_Z, 0.1)
    links.append(f"""
        <visual name="post">
          <pose>0 0 {-(GATE_INNER / 2 + bar + post_h / 2)} 0 0 0</pose>
          <geometry><box><size>0.2 0.2 {post_h}</size></box></geometry>
          <material><ambient>0.15 0.15 0.15 1</ambient><diffuse>0.15 0.15 0.15 1</diffuse></material>
        </visual>""")
    return f"""
    <model name="gate_{i}">
      <static>true</static>
      <pose>{x:.3f} {y:.3f} {z:.3f} 0 0 {yaw:.4f}</pose>
      <link name="frame">{''.join(links)}
      </link>
    </model>"""


GROUND_Z = -3.0
# landmark palette: grays, blues, greens, purples -- never orange/red, so the
# HSV gate detector is not distracted; gives course memory places to recognise
LANDMARK_COLORS = ["0.55 0.55 0.58", "0.25 0.32 0.55", "0.20 0.45 0.35", "0.42 0.30 0.55",
                   "0.75 0.75 0.72", "0.15 0.18 0.22", "0.30 0.50 0.65", "0.60 0.62 0.40"]


def scenery(gates: list[dict], seed: int = 60535) -> str:
    """Seeded pillars and blocks scattered along the course, outside a +-8 m flight corridor."""
    import random
    rnd = random.Random(seed)
    xs = [g["x"] for g in gates]
    out = []
    for i in range(140):
        x = rnd.uniform(min(xs) - 40, 25)
        y = rnd.choice([-1, 1]) * rnd.uniform(8, 45)
        w, d, h = rnd.uniform(1, 5), rnd.uniform(1, 5), rnd.uniform(4, 35)
        c = rnd.choice(LANDMARK_COLORS)
        out.append(f"""
    <model name="lm_{i}"><static>true</static><pose>{x:.2f} {y:.2f} {GROUND_Z + h / 2:.2f} 0 0 {rnd.uniform(0, 3.14):.2f}</pose>
      <link name="l"><visual name="v"><geometry><box><size>{w:.2f} {d:.2f} {h:.2f}</size></box></geometry>
        <material><ambient>{c} 1</ambient><diffuse>{c} 1</diffuse></material></visual>
        <collision name="c"><geometry><box><size>{w:.2f} {d:.2f} {h:.2f}</size></box></geometry></collision></link></model>""")
    return "".join(out)


def scenery_path(course: list[dict], seed: int = 60535) -> str:
    """Landmarks for a winding course: seeded boxes 8-45 m from the flight path (never on it)."""
    import random
    from gen_course import seg_dist
    rnd = random.Random(seed)
    pts = [(0.0, 0.0)] + [(g["x"], g["y"]) for g in course]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    length = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
    n_target = int(140 * length / 160)          # same density as the 6-gate course
    out, tries = [], 0
    while len(out) < n_target and tries < 50 * n_target:
        tries += 1
        x, y = rnd.uniform(min(xs) - 45, max(xs) + 45), rnd.uniform(min(ys) - 45, max(ys) + 45)
        d = min(seg_dist((x, y), a, b) for a, b in zip(pts, pts[1:]))
        if not 8.0 <= d <= 45.0:
            continue
        w, dd, h = rnd.uniform(1, 5), rnd.uniform(1, 5), rnd.uniform(4, 35)
        c = rnd.choice(LANDMARK_COLORS)
        i = len(out)
        out.append(f"""
    <model name="lm_{i}"><static>true</static><pose>{x:.2f} {y:.2f} {GROUND_Z + h / 2:.2f} 0 0 {rnd.uniform(0, 3.14):.2f}</pose>
      <link name="l"><visual name="v"><geometry><box><size>{w:.2f} {dd:.2f} {h:.2f}</size></box></geometry>
        <material><ambient>{c} 1</ambient><diffuse>{c} 1</diffuse></material></visual>
        <collision name="c"><geometry><box><size>{w:.2f} {dd:.2f} {h:.2f}</size></box></geometry></collision></link></model>""")
    return "".join(out)


def aigp_to_course(gates: list[dict]) -> list[dict]:
    """AI-GP gates.json (Unreal: y right, z up; logged z ~0.75 m above the opening) -> ENU course."""
    return [dict(id=g["id"], x=g["x"], y=-g["y"], z=g["z"] + GATE_Z_TO_CENTER,
                 yaw=-quat_to_yaw(g["qw"], g["qx"], g["qy"], g["qz"]) + math.pi / 2) for g in gates]


def world_sdf(course: list[dict], landmarks: str) -> str:
    """course: ENU gates with opening centre (x, y, z) and travel direction yaw."""
    models = [gate_model(g["id"], g["x"], g["y"], g["z"], g["yaw"]) for g in course]
    return f"""<?xml version="1.0"?>
<sdf version="1.9">
  <world name="aigp_course">
    <physics type="ode">
      <max_step_size>0.004</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>250</real_time_update_rate>
    </physics>
    <gravity>0 0 -9.8</gravity>
    <magnetic_field>6e-06 2.3e-05 -4.2e-05</magnetic_field>
    <atmosphere type="adiabatic"/>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <plugin filename="gz-sim-air-pressure-system" name="gz::sim::systems::AirPressure"/>
    <plugin filename="gz-sim-magnetometer-system" name="gz::sim::systems::Magnetometer">
      <use_units_gauss>false</use_units_gauss>
      <use_earth_frame_ned>false</use_earth_frame_ned>
    </plugin>
    <plugin filename="gz-sim-air-speed-system" name="gz::sim::systems::AirSpeed"/>
    <plugin filename="gz-sim-apply-link-wrench-system" name="gz::sim::systems::ApplyLinkWrench"/>
    <plugin filename="gz-sim-navsat-system" name="gz::sim::systems::NavSat"/>
    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>
    <scene>
      <grid>false</grid>
      <ambient>0.45 0.45 0.45 1</ambient>
      <background>0.35 0.37 0.40 1</background>
      <shadows>false</shadows>
    </scene>
    <light name="sun" type="directional">
      <pose>0 0 200 0 0 0</pose>
      <cast_shadows>false</cast_shadows>
      <intensity>1</intensity>
      <direction>-0.3 0.4 -0.85</direction>
      <diffuse>0.85 0.85 0.85 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
    </light>
    <model name="ground_plane">
      <static>true</static>
      <pose>0 0 {GROUND_Z} 0 0 0</pose>
      <link name="link">
        <collision name="collision"><geometry><plane><normal>0 0 1</normal><size>600 600</size></plane></geometry></collision>
        <visual name="visual"><geometry><plane><normal>0 0 1</normal><size>600 600</size></plane></geometry>
          <material><ambient>0.30 0.30 0.32 1</ambient><diffuse>0.30 0.30 0.32 1</diffuse></material></visual>
      </link>
    </model>
    <model name="start_pad">
      <static>true</static>
      <pose>0 0 {(GROUND_Z - 0.0) / 2:.3f} 0 0 0</pose>
      <link name="link">
        <collision name="c"><geometry><box><size>3 3 {-GROUND_Z:.3f}</size></box></geometry></collision>
        <visual name="v"><geometry><box><size>3 3 {-GROUND_Z:.3f}</size></box></geometry>
          <material><ambient>0.2 0.2 0.22 1</ambient><diffuse>0.2 0.2 0.22 1</diffuse></material></visual>
      </link>
    </model>{''.join(models)}{landmarks}
    <include>
      <uri>model://x500_race_cam</uri>
      <name>racer</name>
      <pose>0 0 0.25 0 0 {math.pi:.4f}</pose>
    </include>
    <spherical_coordinates>
      <surface_model>EARTH_WGS84</surface_model>
      <world_frame_orientation>ENU</world_frame_orientation>
      <latitude_deg>41.7002</latitude_deg>
      <longitude_deg>-86.2379</longitude_deg>
      <elevation>220</elevation>
    </spherical_coordinates>
  </world>
</sdf>
"""


RACE_CAM_SDF = """<?xml version="1.0"?>
<sdf version="1.9">
  <model name="x500_race_cam">
    <include merge="true"><uri>x500</uri></include>
    <link name="camera_link">
      <pose relative_to="base_link">0.12 0 0.12 0 -0.3491 0</pose>
      <inertial><mass>0.05</mass>
        <inertia><ixx>4e-5</ixx><iyy>4e-5</iyy><izz>4e-5</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia>
      </inertial>
      <sensor name="camera" type="camera">
        <gz_frame_id>camera_link</gz_frame_id>
        <camera>
          <horizontal_fov>1.5708</horizontal_fov>
          <image><width>640</width><height>360</height><format>R8G8B8</format></image>
          <clip><near>0.1</near><far>400</far></clip>
        </camera>
        <always_on>1</always_on>
        <update_rate>30</update_rate>
        <topic>race_camera</topic>
      </sensor>
    </link>
    <joint name="camera_joint" type="fixed">
      <parent>base_link</parent>
      <child>camera_link</child>
    </joint>
  </model>
</sdf>
"""

RACE_CAM_CONFIG = """<?xml version="1.0"?>
<model><name>x500_race_cam</name><version>1.0</version><sdf version="1.9">model.sdf</sdf>
<description>PX4 x500 with the AI-GP camera: 640x360, 90 deg HFOV, 20 deg up-tilt, 30 Hz.</description></model>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--gates", help="gates.json from a ground-truth AI-GP run (Unreal frame)")
    src.add_argument("--course", help="ENU course json from gen_course.py")
    ap.add_argument("--name", default=None, help="world/course name (default: aigp_course or the course file stem)")
    ap.add_argument("--outdir", default="sim/gz")
    args = ap.parse_args()
    out = Path(args.outdir)
    if args.gates:
        gates = json.load(open(args.gates))["gates"]
        course, name = aigp_to_course(gates), args.name or "aigp_course"
        landmarks = scenery(gates)              # original layout: keeps the recorded memory valid
    else:
        course = json.load(open(args.course))["gates"]
        name = args.name or Path(args.course).stem
        landmarks = scenery_path(course)
    (out / "worlds").mkdir(parents=True, exist_ok=True)
    (out / "models" / "x500_race_cam").mkdir(parents=True, exist_ok=True)
    (out / "worlds" / f"{name}.sdf").write_text(world_sdf(course, landmarks))
    (out / "models" / "x500_race_cam" / "model.sdf").write_text(RACE_CAM_SDF)
    (out / "models" / "x500_race_cam" / "model.config").write_text(RACE_CAM_CONFIG)
    # course file for the referee / guidance (Gazebo ENU, opening centres)
    json.dump(dict(frame="gazebo ENU", gates=course), open(out / f"{name}.json", "w"), indent=1)
    if name == "aigp_course":
        json.dump(dict(frame="gazebo ENU", gates=course), open(out / "course.json", "w"), indent=1)
    print(f"wrote {out/'worlds'/(name + '.sdf')}: {len(course)} gates, "
          f"{landmarks.count('<model ')} landmarks; course file {out/(name + '.json')}")


if __name__ == "__main__":
    main()
