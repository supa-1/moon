#ifndef ARM_CONTROLLER_H
#define ARM_CONTROLLER_H
#include <stdint.h>
#include <stddef.h>

#define ARM_AXES 4
/* WAYPOINT has a separate base envelope; camera MOVE keeps its original one. */
#define ARM_WAYPOINT_BASE_MIN_DEG (-180.0f)
#define ARM_WAYPOINT_BASE_MAX_DEG 180.0f
#define ARM_WAYPOINT_STEP_DEG 0.5f
#define ARM_WAYPOINT_WAIT_MS 150u
typedef enum { ARM_DISARMED, ARM_ARMING, ARM_READY, ARM_MOVING,
               ARM_AT_TARGET, ARM_RETURNING, ARM_STOPPED, ARM_FAULT,
               ARM_SEQUENCE_DONE, ARM_HOMING, ARM_STANDBY } ArmState;
typedef enum { ARM_CONTROL_ORIGINAL = 0, ARM_CONTROL_FEEDBACK = 1 } ArmControlMode;
typedef enum { ARM_ENCODER_SIGNED56 = 0, ARM_ENCODER_SIGNED32 = 1 } ArmEncoderFormat;
typedef struct {
    uint8_t protocol_confirmed;
    ArmControlMode control_mode;
    ArmEncoderFormat encoder_format;
    uint8_t encoder_offset; /* 0x92 reply: 1 for legacy signed56, usually 4 for signed32. */
    uint8_t stop_opcode;
    uint8_t bus[ARM_AXES];
    uint16_t id[ARM_AXES];
    float counts_per_degree[ARM_AXES];
    int8_t direction[ARM_AXES];
    float min_delta_deg[ARM_AXES], max_delta_deg[ARM_AXES];
    float speed_deg_s, segment_deg, arrival_tolerance_deg;
    uint32_t heartbeat_timeout_ms, reply_timeout_ms, segment_timeout_ms, poll_ms;
} ArmConfig;
typedef struct {
    /* send returns 1 accepted, 0 temporarily busy, -1 bus error. */
    int (*send)(void *ctx, uint8_t bus, uint16_t id, const uint8_t data[8]);
    void (*stop_all)(void *ctx);
    void (*event)(void *ctx, const char *kind, const char *detail);
    void *ctx;
} ArmIO;
typedef struct {
    ArmConfig config;
    ArmIO io;
    ArmState state;
    const char *fault;
    int64_t baseline[4], position[4], goal[4], segment[4];
    uint32_t now, heartbeat_at, sent_at, segment_at, poll_at, busy_at, motion_at;
    uint8_t baseline_valid, feedback_mask, pending, pending_axis, pending_opcode;
    uint8_t scan_axis, command_axis, segment_active, settled_scans;
    uint8_t send_busy;
    uint8_t diagnostic, raw_position[4][8];
    int32_t original_counts[4];
    uint32_t original_sent_at, original_delay_ms;
    uint8_t original_stage, original_turn, startup_started;
    /* Commanded absolute counts; valid only after a completed reference/target.
     * During a timed waypoint, accepted increments update this ledger but no
     * second transaction may use it before completion. It is not feedback. */
    int64_t commanded[4];
    uint8_t commanded_valid, waypoint_chain, waypoint_active, waypoint_reference;
    uint8_t waypoint_waiting;
    uint32_t waypoint_sent_at;
} ArmController;

void arm_init(ArmController *c, const ArmConfig *config, const ArmIO *io, uint32_t now);
/* Called once by board startup; independent of USB/host ARM and heartbeats. */
const char *arm_startup_home(ArmController *c, uint32_t now);
const char *arm_state_name(ArmState state);
const char *arm_arm(ArmController *c, uint32_t now);
/* Leave a READY session at the reference pose without any motor command. */
const char *arm_standby(ArmController *c, uint32_t now);
const char *arm_read_encoders(ArmController *c, uint32_t now);
const char *arm_move(ArmController *c, float x_mm, float y_mm, float z_mm, uint32_t now);
const char *arm_return(ArmController *c, uint32_t now);
const char *arm_waypoint(ArmController *c, const float joints[4], unsigned reference, uint32_t now);
void arm_stop(ArmController *c, const char *reason, uint32_t now);
void arm_disarm(ArmController *c, uint32_t now);
void arm_fail(ArmController *c, const char *reason, uint32_t now);
void arm_heartbeat(ArmController *c, uint32_t now);
void arm_tick(ArmController *c, uint32_t now);
void arm_can_rx(ArmController *c, uint8_t bus, uint16_t id, const uint8_t *data, uint8_t dlc, uint32_t now);
int arm_ik(float x_mm, float y_mm, float z_mm, float joints[4]);
int arm_decode_encoder(const ArmConfig *config, const uint8_t data[8], int64_t *value);
void arm_pack_i32(int32_t value, uint8_t out[4]);
#endif
