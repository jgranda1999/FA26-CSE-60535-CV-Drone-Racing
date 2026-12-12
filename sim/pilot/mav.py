"""
MAVLink link to PX4 SITL for offboard velocity control.

The command interface is the one the UAV-ND AI-GP autopilot uses
(`send_velocity_target`: SET_POSITION_TARGET_LOCAL_NED with a velocity-only
type mask, LOCAL_NED or BODY_NED frame); see UAV-ND/ai-gp-autopilot
`controller.py`. Here PX4 runs the attitude / thrust loops, so the pilot only
has to produce velocity and yaw-rate setpoints.
"""

from __future__ import annotations

import math
import threading
import time

from pymavlink import mavutil

# velocity + yaw-rate only (ignore position, acceleration, yaw)
VEL_YAWRATE_MASK = 0b0000_0101_1100_0111
PX4_OFFBOARD = (mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 6)   # main mode 6 = OFFBOARD

SITL_PARAMS = {
    "CBRK_SUPPLY_CHK": 894281,   # no power module in SITL
    "COM_RC_IN_MODE": 4,         # no RC transmitter
    "NAV_RCL_ACT": 0,
    "NAV_DLL_ACT": 0,
    "COM_OF_LOSS_T": 1.0,
    "MPC_XY_VEL_MAX": 20.0,
    "MPC_Z_VEL_MAX_UP": 6.0,
    "MPC_Z_VEL_MAX_DN": 4.0,
    "MPC_TILTMAX_AIR": 55.0,
    "MPC_ACC_HOR_MAX": 10.0,
    "MPC_ACC_UP_MAX": 6.0,
    "MPC_ACC_DOWN_MAX": 4.0,
    "MPC_YAWRAUTO_MAX": 120.0,
    "MC_YAWRATE_MAX": 150.0,
}


class MavLink:
    def __init__(self, url: str = "udpin:0.0.0.0:14540"):
        self.m = mavutil.mavlink_connection(url, source_system=255, source_component=190)
        self.t0 = time.time()
        self.state: dict = {}
        self._run = True
        self.m.wait_heartbeat(timeout=30)
        self._rx = threading.Thread(target=self._rx_loop, daemon=True)
        self._rx.start()
        self._hb = threading.Thread(target=self._hb_loop, daemon=True)
        self._hb.start()

    # -- background loops ----------------------------------------------------
    def _hb_loop(self):
        while self._run:
            self.m.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_GCS, mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
            time.sleep(0.5)

    def _rx_loop(self):
        while self._run:
            msg = self.m.recv_match(blocking=True, timeout=0.5)
            if msg is None:
                continue
            t = msg.get_type()
            if t == "HEARTBEAT" and msg.get_srcComponent() == 1:
                self.state["armed"] = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
                self.state["custom_mode"] = msg.custom_mode
            elif t in ("ATTITUDE", "LOCAL_POSITION_NED", "HIGHRES_IMU", "STATUSTEXT", "PARAM_VALUE",
                       "COMMAND_ACK", "EXTENDED_SYS_STATE"):
                self.state[t] = msg
                self.state[t + "_t"] = time.time()
                if t == "HIGHRES_IMU":
                    # cumulative body yaw angle from the gyro z axis (deg), like the AI-GP IMU log
                    tu = msg.time_usec * 1e-6
                    last = self.state.get("_imu_tu")
                    if last is not None and 0 < tu - last < 0.2:
                        self.state["gyro_yaw_deg"] = self.state.get("gyro_yaw_deg", 0.0) + \
                            math.degrees(0.5 * (msg.zgyro + self.state.get("_imu_wz", msg.zgyro)) * (tu - last))
                    self.state["_imu_tu"], self.state["_imu_wz"] = tu, msg.zgyro
                if t == "STATUSTEXT":
                    print(f"[px4] {msg.text}", flush=True)

    def close(self):
        self._run = False

    # -- commands --------------------------------------------------------------
    def _boot_ms(self) -> int:
        return int((time.time() - self.t0) * 1000) & 0xFFFFFFFF

    def set_params(self, params: dict = SITL_PARAMS):
        for k, v in params.items():
            ptype = (mavutil.mavlink.MAV_PARAM_TYPE_INT32 if isinstance(v, int)
                     else mavutil.mavlink.MAV_PARAM_TYPE_REAL32)
            self.m.param_set_send(k, float(v), ptype)
            time.sleep(0.05)

    def request_streams(self, hz: float = 50.0):
        for msg_id in (mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE, mavutil.mavlink.MAVLINK_MSG_ID_LOCAL_POSITION_NED,
                       mavutil.mavlink.MAVLINK_MSG_ID_HIGHRES_IMU):
            self.m.mav.command_long_send(self.m.target_system, self.m.target_component,
                                         mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                                         msg_id, int(1e6 / hz), 0, 0, 0, 0, 0)

    def velocity(self, vn: float, ve: float, vd: float, yaw_rate: float = 0.0,
                 frame: int = mavutil.mavlink.MAV_FRAME_LOCAL_NED):
        self.m.mav.set_position_target_local_ned_send(
            self._boot_ms(), self.m.target_system, self.m.target_component, frame,
            VEL_YAWRATE_MASK, 0, 0, 0, vn, ve, vd, 0, 0, 0, 0, yaw_rate)

    def set_offboard(self):
        self.m.mav.command_long_send(self.m.target_system, self.m.target_component,
                                     mavutil.mavlink.MAV_CMD_DO_SET_MODE, 0,
                                     PX4_OFFBOARD[0], PX4_OFFBOARD[1], 0, 0, 0, 0, 0)

    def land(self):
        """Switch PX4 to its LAND mode (no offboard setpoints needed afterwards)."""
        self.m.mav.command_long_send(self.m.target_system, self.m.target_component,
                                     mavutil.mavlink.MAV_CMD_NAV_LAND, 0, 0, 0, 0, 0, 0, 0, 0)

    def arm(self, arm: bool = True):
        self.m.mav.command_long_send(self.m.target_system, self.m.target_component,
                                     mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0,
                                     1 if arm else 0, 0, 0, 0, 0, 0, 0)

    def engage(self, timeout: float = 20.0) -> bool:
        """Stream zero setpoints, switch to OFFBOARD and arm (retrying until confirmed)."""
        t_end = time.time() + timeout
        while time.time() < t_end:
            self.velocity(0, 0, 0)
            if (self.state.get("custom_mode", 0) >> 16) & 0xFF != 6:
                self.set_offboard()
            elif not self.state.get("armed"):
                self.arm(True)
            else:
                return True
            time.sleep(0.05)
        return False
