# BPX STM32 controller (1.4.0 release)

This is the RoboMaster C board / STM32F407IG firmware. USB CDC carries target coordinates from Jetson. The original source directory is unchanged; this project is the updated working copy. No gripper command is implemented.

This release preserves the user's updated camera-coordinate corrections in
`Core/Inc/arm_protocol.h`: `ARM_TARGET_Y_OFFSET_MM=45.0f` and
`ARM_TARGET_Z_OFFSET_MM=40.0f`. They are added once on receipt of MOVE before
coordinate conversion and inverse kinematics. Rebuild and flash after changing
these values; do not add them again on Jetson. The periodic gripper commands and
one-second closing delay are implemented on Jetson and require no MCU logic change.

## Startup and waiting for Jetson

Every MCU boot/reset starts HOMING after CAN initialization. The original A6 sequence waits 5000 ms, sends shoulder and elbow initialization, waits 3000 ms, sends wrist initialization, waits 1500 ms, sends the base offset, waits 3000 ms, sends base zero, then waits 1500 ms. Total nominal duration is 14 seconds. The startup elbow direction is 01; RETURN uses 00. Exact bytes and CAN IDs are in [COMMISSIONING.md](../docs/COMMISSIONING.md).

Startup needs neither USB nor host heartbeats. USB enumeration/disconnection does not interrupt HOMING. STOP, DISARM and CAN errors cancel it; it cannot restart during the same boot. Finishing changes state to STANDBY without issuing STOP: the motors hold their commanded positions while waiting for Jetson. There is no hardcoded target and no automatic A8 movement after initialization.

Jetson's run command waits for HOMING to finish, establishes its ARM session, and sends MOVE only after a valid target is available. In the default original-command mode, ARM can begin only at STANDBY and enters READY; it does not move motors or repeat startup. Timed initialization assumes the original observation pose, rather than measuring a physical home or writing motor zero offsets.

## Default original commands and optional feedback

`Core/Inc/arm_board_config.h` defaults to `ARM_PROTOCOL_CONFIRMED=1` and `ARM_CONTROL_MODE=ARM_CONTROL_ORIGINAL`. No extra protocol unlock or encoder diagnostic is required. MOVE uses the original A8 bytes, axis order, scales and waits; signed increments use correct int32 little-endian encoding. SEQUENCE_DONE means commands and waits completed, not measured arrival. RETURN from SEQUENCE_DONE executes the original A6 return sequence and eventually enters READY. A subsequent STANDBY command ends the host session without CAN/STOP and returns to indefinite idle holding. DISARM still sends STOP and invalidates the reference; it cannot be used to re-arm from an unknown pose.

`ARM_CONTROL_FEEDBACK` is optional: after the same boot sequence, ARM captures stable encoder baselines; MOVE/RETURN use bounded segments and fresh 0x92 replies, with AT_TARGET reserved for measured arrival. Its reply layout and units must match the motors. READ_ENCODERS is an optional DISARMED/STANDBY diagnostic and does not arm or move the motors.

The original geometry and eye-in-hand transform remain: links 400/300/225 mm, reference angles -22.82/152.82 degrees, camera offsets 190/180 mm and initial terminal orientation 130 degrees. Targets are camera coordinates in millimetres. New targets are accepted only at READY, at the reference observation pose. Software bounds are configured limits, not measured mechanical stops.

## Source layout

- `Core/Src/arm_controller.c`: nonblocking startup, original MOVE/RETURN, optional feedback control, inverse kinematics and integer command encoding.
- `Core/Src/arm_protocol.c`: CRC16 framing, state checks, replay rejection and replies.
- `Core/Src/arm_transport.c`: HAL CAN/USB queues, one-time startup invocation and STOP handling.
- `Core/Src/main.c`: peripheral initialization and service loop.
- `USB_DEVICE/App/usbd_cdc_if.c`: USB receive/transmit callbacks.
- `MDK-ARM/STM32F407IGHx.uvprojx`: complete ARMCC 5 project. Keep Level 2 (-O2) and Use MicroLIB for the local 32 KiB linker limit.
- `GCC/`: optional GNU ARM startup/linker/build support.

## Fault handling and validation

After ARM, Jetson sends heartbeats every 200 ms; a 1500 ms timeout stops motion. STOP aborts queued CAN motion, sends the original 0x81 stop frame and invalidates the reference. CAN errors, communication errors while armed and motion timeouts also abort the sequence. Accepted motion frames are not automatically retransmitted. Startup does not use the host heartbeat watchdog, but send failures and startup timeouts still abort it.

`tests/firmware_core_test.c` verifies startup bytes/order/timing, offline startup, cancellation, busy mailboxes, rollover, original motion and optional feedback using a software motor model. [VALIDATION.md](../docs/VALIDATION.md) and [BUILD_RECORD.json](../docs/BUILD_RECORD.json) contain the actual build/test results. The supplied `bpx_jetson_arm_v1.4.0.hex` is a fresh Keil build using the current Y+45/Z+40 corrections. No hardware was flashed or exercised during this update.
