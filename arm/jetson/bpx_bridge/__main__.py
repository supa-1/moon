"""Headless Jetson command line. Actual motion always needs explicit flags."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import logging
import math
import os
import signal
import sys
import time

from .client import RobotClient, RobotError
try:
    from mission.messages import say
except ImportError:
    def say(step, result, detail=''):
        print('[%s][%s] %s' % (result, step, detail), flush=True)

from .target_gate import TargetGate
from .gripper import GripperConfig, HiwonderGripper


def _vision_args(parser):
    parser.add_argument("--config", help="Vision JSON configuration file")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda:0 or ultralytics device index")
    parser.add_argument("--segmentation", choices=("bbox", "sam2"), default="bbox")
    parser.add_argument("--class-id", type=int, default=None)


def _motion_args(command):
    command.add_argument("--port", default="/dev/bpx-arm")
    command.add_argument("--execute", action="store_true", help="Explicitly permit motion")
    command.add_argument("--confirm-reference", action="store_true", help="Compatibility flag; ARM requires completed startup reset (STANDBY)")
    command.add_argument("--motion-timeout", type=float, default=130.0)
    command.add_argument("--return-after", type=float, default=None, metavar="SECONDS", help="Return then enter STANDBY; with --gripper defaults to 5 seconds from the first close command; arm-only defaults to holding until Ctrl+C")
    command.add_argument("--gripper", action="store_true", help="Open before observation/reach, delay after MOVE, then repeat close commands until returned to reference")
    command.add_argument("--basket", action="store_true", help="After grasp and reference return, carry to fixed shoulder-frame (0,250,-125) mm, release, and return; requires --gripper and v1.5 firmware")
    command.add_argument("--gripper-port", default="/dev/ttyTHS1")
    command.add_argument("--gripper-id", type=int, default=1)
    command.add_argument("--gripper-open", type=int, default=350)
    command.add_argument("--gripper-close", type=int, default=700)
    command.add_argument("--gripper-move-ms", type=int, default=500)
    command.add_argument("--gripper-close-delay", type=float, default=1.0, metavar="SECONDS", help="Delay after checked arm MOVE completion before closing (default: 1 second)")
    command.add_argument("--gripper-repeat-ms", type=int, default=1000, help="Interval between intentional close commands through RETURN (default: 1000 ms)")
    command.add_argument("--gripper-feedback", action="store_true", help="Require controller position feedback; default uses timed commands like the verified reference program")


def parser():
    p = argparse.ArgumentParser(description="BPX Jetson vision -> STM32 USB arm, with optional UART bus gripper")
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("simulate", help="In-memory protocol demo; does not access hardware")
    commands.add_parser("basket-plan", help="Print the fixed basket route; no camera, arm, or gripper connection")
    preview = commands.add_parser("preview", help="Observe and print camera coordinates; never opens the MCU")
    _vision_args(preview)
    for command in ("status", "stop", "disarm", "encoders"):
        sub = commands.add_parser(command)
        sub.add_argument("--port", default="/dev/bpx-arm")
    run = commands.add_parser("run", help="One reference-pose observation and positional reach")
    _vision_args(run)
    _motion_args(run)
    run.add_argument("--confidence", type=float, default=0.65)
    run.add_argument("--stable-samples", type=int, default=3,
                     help="Frames required before the single MOVE: 1 accepts the first fresh valid frame; default 3 checks stability")
    run.add_argument("--stability-mm", type=float, default=8.0)
    run.add_argument("--max-age-ms", type=int, default=750)
    run.add_argument("--target-timeout", type=float, default=60.0)
    move = commands.add_parser("move", help="Reach explicit camera coordinates in mm without opening a camera")
    _motion_args(move)
    for axis in ("x", "y", "z"):
        move.add_argument(f"--{axis}", type=float, required=True, help=f"Commanded camera {axis} coordinate (mm); sent with age=0")
    claw = commands.add_parser("gripper", help="9600-baud bus-servo controller diagnostics and explicit actions; no arm connection")
    claw.add_argument("action", choices=("status", "open", "close", "stop", "unload"))
    claw.add_argument("--port", default="/dev/ttyTHS1")
    claw.add_argument("--id", type=int, default=1)
    claw.add_argument("--open-position", type=int, default=350)
    claw.add_argument("--close-position", type=int, default=700)
    claw.add_argument("--move-ms", type=int, default=500)
    claw.add_argument("--feedback", action="store_true", help="Require position feedback for open/close; status always reads feedback")
    claw.add_argument("--execute", action="store_true", help="Required for open, close, stop and unload; unload releases holding torque")
    return p


def _make_vision(args):
    from arm_vision import VisionSystem
    return VisionSystem(config_path=args.config, device=args.device,
                        segmentation=args.segmentation, target_class_id=args.class_id)


def _make_gripper(args):
    if args.command == "gripper":
        config = GripperConfig(port=args.port, servo_id=args.id,
                               open_position=args.open_position, close_position=args.close_position,
                               move_ms=args.move_ms, feedback=args.feedback)
    elif getattr(args, "gripper", False):
        if os.path.realpath(args.port) == os.path.realpath(args.gripper_port):
            raise ValueError("Arm USB and gripper UART must use different ports")
        config = GripperConfig(port=args.gripper_port, servo_id=args.gripper_id,
                               open_position=args.gripper_open, close_position=args.gripper_close,
                               move_ms=args.gripper_move_ms, feedback=args.gripper_feedback)
    else:
        return None
    return HiwonderGripper(config)


def _check_gripper_phase(client, state):
    client.check_health()
    if client.state != state:
        raise RobotError(f"Controller left {state}; cancelling gripper action ({client.state})")


def _prepare_gripper(client, gripper):
    if gripper is not None:
        _check_gripper_phase(client, "READY")
        position = gripper.open(health_check=lambda: _check_gripper_phase(client, "READY"))
        if position is None:
            print("Gripper open command and timed wait completed; actual opening is not measured. Acquiring a new target next.", flush=True)
        else:
            print(f"Gripper open confirmed: position={position}. Acquiring a new target next.", flush=True)
    # Ignore queued camera frames captured before the claw finished opening.
    return time.monotonic()


class _RepeatedGrasp:
    """Drive periodic UART writes on the same thread as the arm command loop."""

    def __init__(self, client, gripper, expected, started, interval_s):
        self.client, self.gripper = client, gripper
        self.expected = expected
        self.started = started
        self.interval_s = interval_s
        self.next_send = started + interval_s
        self.returning = False
        self.finished = False
        self.phase_states = None

    def check_health(self):
        self.client.check_health()
        allowed = set(self.phase_states) if self.phase_states is not None else {self.expected}
        if self.phase_states is None and self.returning:
            allowed.update({"RETURNING", "READY"})
        if self.client.state not in allowed:
            raise RobotError(f"Controller left grasp/return sequence ({self.client.state})")

    def tick(self):
        self.check_health()
        # READY may arrive from the reader while the RETURN exchange is waiting
        # to consume DONE. Do not issue another close command at that point.
        if self.finished or (self.returning and self.client.state == "READY"):
            return
        if time.monotonic() >= self.next_send:
            sent = self.gripper.refresh_grasp(health_check=self.check_health)
            # Skip missed slots instead of bursting old commands after a delay.
            self.next_send = sent + self.interval_s


def _finish_gripper(client, gripper, result, args, completed_at):
    if result.kind != "DONE" or result.fields not in {("AT_TARGET",), ("SEQUENCE_DONE",)}:
        raise RobotError(f"Unexpected MOVE completion: {result}")
    if gripper is None:
        return
    expected = result.fields[0]
    _check_gripper_phase(client, expected)
    status = client.status()
    if status.state != expected or status.fault != "NONE":
        raise RobotError(f"Controller not ready for grasp: {status}")
    _check_gripper_phase(client, expected)
    print(f"Arm MOVE completed. Waiting {args.gripper_close_delay:g}s from MOVE completion before closing gripper.", flush=True)
    close_at = completed_at + args.gripper_close_delay
    while time.monotonic() < close_at:
        _check_gripper_phase(client, expected)
        time.sleep(min(0.02, max(0.0, close_at - time.monotonic())))
    # Refresh the state after the delay: an earlier DONE must not authorize a
    # close if the arm has since stopped, faulted, or lost its reference.
    status = client.status()
    if status.state != expected or status.fault != "NONE":
        raise RobotError(f"Controller not ready for grasp after delay: {status}")
    started = gripper.start_repeated_grasp(health_check=lambda: _check_gripper_phase(client, expected))
    until = "the basket release point" if getattr(args, "basket", False) else "RETURN completes"
    say("夹爪闭合", "开始", "按原时序重复闭合；尚未测量夹持是否成功")
    print(f"Closing gripper repeatedly every {args.gripper_repeat_ms} ms until {until}.", flush=True)
    return _RepeatedGrasp(client, gripper, expected, started, args.gripper_repeat_ms / 1000.0)


def _release_gripper(gripper):
    if gripper is None:
        return
    try:
        if gripper.motion_pending:
            try:
                gripper.stop()
            except Exception as exc:
                logging.error("Unable to stop pending gripper action: %s", exc)
    finally:
        # Never open or unload while closing a connection: an object may be held.
        try:
            gripper.close()
        except Exception as exc:
            logging.error("Unable to close gripper UART: %s", exc)


def _gripper_command(args):
    if args.action != "status" and not args.execute:
        raise RobotError(f"gripper {args.action} requires --execute")
    gripper = _make_gripper(args)
    try:
        probe = args.action == "status" or (args.action in {"open", "close"} and args.feedback)
        position = gripper.connect(probe=probe)
        if args.action == "open":
            position = gripper.open()
        elif args.action == "close":
            position = gripper.grasp()
        elif args.action == "stop":
            gripper.stop()
        elif args.action == "unload":
            gripper.unload()
        print(json.dumps({"action": args.action, "port": args.port, "id": args.id,
                          "position": position, "position_measured": position is not None,
                          "object_capture_verified": False}), flush=True)
    finally:
        _release_gripper(gripper)


def _preview(args):
    vision = _make_vision(args)
    try:
        vision.start()
        while True:
            observation = vision.observe()
            if observation is None:
                print(json.dumps({"valid": False}), flush=True)
            else:
                print(json.dumps({"valid": True, "camera_position_mm": [round(float(v) * 1000, 3) for v in observation.position_m],
                                  "confidence": float(observation.confidence), "target_id": observation.target_id,
                                  "age_ms": round((time.monotonic() - observation.captured_monotonic) * 1000)}), flush=True)
    finally:
        vision.close()


def _validate_motion_args(args):
    if getattr(args, "basket", False) and not args.gripper:
        raise ValueError("--basket requires --gripper")
    if not args.execute and not getattr(args, "basket", False):
        raise RobotError(f"{args.command} requires --execute. Use preview for vision-only operation.")
    if args.return_after is not None and (not math.isfinite(args.return_after) or args.return_after < 0):
        raise ValueError("--return-after must be a finite nonnegative duration")
    if not math.isfinite(args.motion_timeout) or args.motion_timeout <= 0:
        raise ValueError("Timeouts must be positive and finite")
    if not math.isfinite(args.gripper_close_delay) or args.gripper_close_delay < 0:
        raise ValueError("--gripper-close-delay must be finite and nonnegative")
    if args.gripper_repeat_ms <= 0:
        raise ValueError("--gripper-repeat-ms must be positive")


def _connect_and_arm(client, *, basket=False):
    say("机械臂会话", "开始", "连接 C 板，等待参考姿态就绪")
    status = client.connect()
    print("Controller:", status, flush=True)
    if not status.protocol_ready:
        raise RobotError("Motion is disabled in this firmware configuration.")
    if status.state not in {"HOMING", "STANDBY"}:
        raise RobotError("Controller must finish startup in STANDBY before motion. DISARMED, STOPPED and FAULT cannot establish a reference.")
    if basket:
        # Fail before ARM, opening the claw or reaching for an object.
        client.require_waypoint_support()
    result = client.arm_reference(confirmed=True)
    say("机械臂会话", "反馈", "ARM 返回：%s" % (result.fields,))
    if result.fields != ("READY",):
        raise RobotError(f"Unexpected ARM completion: {result}")
    return time.monotonic()


def _basket_plan(route=None):
    from .basket import build_basket_route, RELEASE_BASE_MM, RELEASE_PITCH_DEG
    outbound, inbound = build_basket_route() if route is None else route
    print(json.dumps({
        "mode": "basket_route_preview", "hardware_connected": False,
        "release_shoulder_frame_mm": RELEASE_BASE_MM,
        "terminal_pitch_from_up_deg": RELEASE_PITCH_DEG,
        "before_route": "grasp, keep closing, original RETURN to observation reference",
        "outbound": [asdict(w) for w in outbound],
        "at_release": "cancel close refresh, finish last close, open to configured open position (default 350), wait",
        "inbound": [asdict(w) for w in inbound],
        "completion": "default firmware uses timed waits; no measured arrival or collision clearance is claimed",
    }, indent=2), flush=True)


def _prepare_basket_route(args):
    if not getattr(args, "basket", False):
        return False
    from .basket import build_basket_route
    # Geometry is checked before any device connection, not after picking up.
    args._basket_route = build_basket_route()
    if not args.execute:
        _basket_plan(args._basket_route)
        return True
    return False


def _check_phase(client, allowed):
    client.check_health()
    if client.state not in allowed:
        raise RobotError(f"Controller left the basket phase ({client.state}); expected {sorted(allowed)}")


def _confirm_basket_completion(client, result, expected):
    if result.kind != "DONE" or result.fields != (expected,):
        raise RobotError(f"Unexpected basket motion completion: {result}")
    _check_phase(client, {expected})
    status = client.status()
    if status.state != expected or status.fault != "NONE":
        raise RobotError(f"Controller is not healthy at basket waypoint: {status}")
    _check_phase(client, {expected})


def _transfer_to_basket(client, args, grasp_cycle, expected):
    """Run only from returned READY; opening is authorized by the release DONE."""
    outbound, inbound = args._basket_route
    gripper = grasp_cycle.gripper
    source = "READY"
    for waypoint in outbound:
        _check_phase(client, {source})
        grasp_cycle.phase_states = {source, "MOVING", expected}
        say("投篓路径", "开始", waypoint.name)
        print(f"Basket waypoint {waypoint.name}: reference joint degrees {waypoint.joints_deg}", flush=True)
        result = client.move_joint_waypoint(waypoint.joints_deg, reference=waypoint.reference,
                                           timeout=args.motion_timeout, on_wait=grasp_cycle.tick)
        _confirm_basket_completion(client, result, expected)
        source = expected
    # Cancel the only refresh scheduler first. Finish waits for the last close
    # and clears its pending state before an open command can be issued.
    grasp_cycle.finished = True
    grasp_cycle.phase_states = {expected}
    gripper.finish_repeated_grasp(health_check=lambda: _check_phase(client, {expected}))
    if gripper.motion_pending:
        raise RobotError("Last close remains pending; refusing basket release")
    _check_phase(client, {expected})
    say("投篓松爪", "开始", "投放路点时序完成，准备张开夹爪")
    print("Release waypoint completed. Opening gripper; object release is not measured.", flush=True)
    gripper.open(health_check=lambda: _check_phase(client, {expected}))
    if gripper.motion_pending:
        raise RobotError("Gripper opening remains pending; refusing basket retreat")
    for waypoint in inbound:
        _check_phase(client, {source})
        target = "READY" if waypoint.reference else expected
        allowed = {source, "MOVING", target}
        say("投篓后回位", "开始", waypoint.name)
        print(f"Basket retreat {waypoint.name}: reference joint degrees {waypoint.joints_deg}", flush=True)
        # No close callback is passed after opening. Health supervision stays.
        result = client.move_joint_waypoint(waypoint.joints_deg, reference=waypoint.reference,
                                           timeout=args.motion_timeout,
                                           on_wait=lambda allowed=allowed: _check_phase(client, allowed))
        _confirm_basket_completion(client, result, target)
        source = target
    if source != "READY":
        raise RobotError("Basket route did not restore the observation reference")
    client.standby()
    print("Basket sequence finished; reference restored and gripper left open. STANDBY.", flush=True)


def _hold_or_return(client, args, result, grasp_cycle=None):
    if result.fields not in {("AT_TARGET",), ("SEQUENCE_DONE",)}:
        raise RobotError(f"Unexpected MOVE completion: {result}")
    original_mode = result.fields == ("SEQUENCE_DONE",)
    if original_mode:
        print("SEQUENCE_DONE: original A8 commands and timed waits completed; actual arrival is not measured.", flush=True)
    else:
        print("AT_TARGET: measured joint positions reached.", flush=True)
    say("机械臂回位", "等待", "等待原保持时序结束，再执行回位")
    return_after = args.return_after
    if grasp_cycle is not None and return_after is None:
        return_after = 5.0
    if return_after is None:
        print("Holding with heartbeat. Ctrl+C sends STOP; it does not return the arm.", flush=True)
        while True:
            client.check_health()
            time.sleep(0.1)
    hold_until = (grasp_cycle.started if grasp_cycle is not None else time.monotonic()) + return_after
    while time.monotonic() < hold_until:
        if grasp_cycle is None:
            client.check_health()
        else:
            grasp_cycle.tick()
        time.sleep(min(0.02, max(0.0, hold_until - time.monotonic())))
    if grasp_cycle is None:
        result = client.return_to_reference(timeout=args.motion_timeout)
    else:
        grasp_cycle.tick()
        if getattr(args, "basket", False):
            # READY is an intermediate pose here, so closing continues through
            # the original RETURN and all subsequent outbound waypoints.
            grasp_cycle.phase_states = {result.fields[0], "RETURNING", "READY"}
        else:
            grasp_cycle.returning = True
        result = client.return_to_reference(timeout=args.motion_timeout, on_wait=grasp_cycle.tick)
    if result.fields != ("READY",):
        raise RobotError(f"Unexpected RETURN completion: {result}")
    if getattr(args, "basket", False):
        if grasp_cycle is None:
            raise RobotError("Basket transfer requires an active gripper grasp")
        _confirm_basket_completion(client, result, "READY")
        _transfer_to_basket(client, args, grasp_cycle,
                            "SEQUENCE_DONE" if original_mode else "AT_TARGET")
        return
    if grasp_cycle is not None:
        grasp_cycle.finished = True
        print("Arm RETURN completed; stopping repeated close commands and retaining torque.", flush=True)
        position = grasp_cycle.gripper.finish_repeated_grasp(
            health_check=lambda: _check_gripper_phase(client, "READY"))
        if position is None:
            print("Last gripper close command and timed wait completed; actual position and object capture are not measured.", flush=True)
        else:
            print(f"Gripper close command completed: measured position={position}. Object capture is not measured.", flush=True)
    client.standby()
    print("Original A6 return sequence completed; reference pose is assumed. STANDBY retains it without a host heartbeat."
          if original_mode else "Returned to measured observation reference; STANDBY retains it without a host heartbeat.", flush=True)


def _run(args):
    _validate_motion_args(args)
    if _prepare_basket_route(args):
        return
    if not math.isfinite(args.target_timeout) or args.target_timeout <= 0:
        raise ValueError("Timeouts must be positive and finite")
    gate = TargetGate(args.stable_samples, args.stability_mm, args.confidence, args.max_age_ms)
    vision = _make_vision(args)
    client = RobotClient(args.port)
    gripper = _make_gripper(args)
    try:
        # Model loading and camera startup occur BEFORE arming the MCU.
        vision.start()
        if gripper is not None:
            gripper.connect(probe=args.gripper_feedback)
        _connect_and_arm(client, basket=getattr(args, "basket", False))
        say("夹爪张开", "开始", "张开后采集新的 RGB-D 图像")
        ready_since = _prepare_gripper(client, gripper)
        say("目标测距", "等待", "筛选新鲜、稳定且有有效深度的魔方目标")
        deadline = time.monotonic() + args.target_timeout
        while time.monotonic() < deadline:
            client.check_health()
            if client.state != "READY":
                raise RobotError("Observation reference lost; refusing target")
            observation = vision.observe()
            if time.monotonic() >= deadline:
                gate.reset("target acquisition deadline exceeded")
                break
            if observation is not None and observation.captured_monotonic <= ready_since:
                gate.reset("observation predates READY")
                continue
            ready = gate.update(observation)
            if ready is None:
                logging.info("Target: %s", gate.reason)
                continue
            # A serial STATUS round trip also checks readiness immediately before sending.
            if client.status().state != "READY":
                raise RobotError("Controller left READY")
            if time.monotonic() >= deadline:
                gate.reset("target acquisition deadline exceeded")
                break
            age_ms = int(max(0, (time.monotonic() - ready.captured_monotonic) * 1000))
            if age_ms > args.max_age_ms:
                gate.reset("observation became stale before send")
                continue
            xyz_mm = tuple(float(v) * 1000.0 for v in ready.position_m)
            print(f"Reaching camera target (mm): {xyz_mm}; target_id={ready.target_id}; age={age_ms}ms", flush=True)
            say("机械臂接近目标", "开始", "准备发送本次新测得的相机坐标，发送前再次检查时效")
            # Output or a STATUS round trip can block; recheck immediately before sending.
            now = time.monotonic()
            if now >= deadline:
                gate.reset("target acquisition deadline exceeded")
                break
            age_ms = int(max(0, (now - ready.captured_monotonic) * 1000))
            if age_ms > args.max_age_ms:
                gate.reset("observation became stale before send")
                continue
            result = client.move_camera_mm(xyz_mm, age_ms, timeout=args.motion_timeout)
            completed_at = time.monotonic()
            say("机械臂接近目标", "反馈", "完成状态=%s；SEQUENCE_DONE 仅表示时序完成" % (result.fields,))
            # Never acquire/send a second eye-in-hand target while displaced from reference.
            vision.close()
            grasp_cycle = _finish_gripper(client, gripper, result, args, completed_at)
            _hold_or_return(client, args, result, grasp_cycle)
            return
        client.check_health()
        if client.state == "READY":
            client.standby()
        requirement = "valid" if args.stable_samples == 1 else "stable"
        raise RobotError(f"No fresh {requirement} target within {args.target_timeout}s ({gate.reason})")
    except KeyboardInterrupt:
        # Operator cancellation of run must also stop the autonomous startup reset.
        # Read-only connections keep their non-interfering close behavior.
        if client.state == "HOMING":
            client._best_effort_stop()
        raise
    finally:
        # Closing an owned, armed link sends STOP; MCU also independently supervises heartbeat.
        try:
            _release_gripper(gripper)
        finally:
            try:
                client.close()
            finally:
                vision.close()


def _move(args):
    _validate_motion_args(args)
    if _prepare_basket_route(args):
        return
    xyz_mm = (args.x, args.y, args.z)
    if not all(math.isfinite(v) and abs(v) <= 3000 for v in xyz_mm) or args.z <= 0:
        raise ValueError("Coordinates must be finite camera millimetres within +/-3000, with z > 0")
    client = RobotClient(args.port)
    gripper = _make_gripper(args)
    try:
        if gripper is not None:
            gripper.connect(probe=args.gripper_feedback)
        _connect_and_arm(client, basket=getattr(args, "basket", False))
        _prepare_gripper(client, gripper)
        print(f"Reaching commanded camera coordinates (mm): {xyz_mm}; age=0 (manual command)", flush=True)
        result = client.move_camera_mm(xyz_mm, 0, timeout=args.motion_timeout)
        completed_at = time.monotonic()
        grasp_cycle = _finish_gripper(client, gripper, result, args, completed_at)
        _hold_or_return(client, args, result, grasp_cycle)
    except KeyboardInterrupt:
        if client.state == "HOMING":
            client._best_effort_stop()
        raise
    finally:
        try:
            _release_gripper(gripper)
        finally:
            client.close()


def main(argv=None):
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    def terminate(signum, frame):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, terminate)
    try:
        if args.command == "simulate":
            from .simulator import demo
            demo()
        elif args.command == "basket-plan":
            _basket_plan()
        elif args.command == "preview":
            _preview(args)
        elif args.command == "run":
            _run(args)
        elif args.command == "move":
            _move(args)
        elif args.command == "gripper":
            _gripper_command(args)
        else:
            with RobotClient(args.port) as client:
                if args.command == "status":
                    print(json.dumps(asdict(client.status()), indent=2))
                elif args.command == "stop":
                    print(client.stop_motion())
                elif args.command == "disarm":
                    print(client.disarm())
                elif args.command == "encoders":
                    print(json.dumps(client.read_encoders(), indent=2))
        return 0
    except KeyboardInterrupt:
        print("Program interrupted by operator.", file=sys.stderr)
        return 130
    except (RobotError, ValueError, ImportError, OSError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
