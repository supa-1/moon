#include "arm_controller.h"
#include <math.h>
#include <string.h>
#include <limits.h>

/* Fixed observation-camera tilt: retain float32 sin/cos of the original
 * 40.0f * 0.01745329251994329577f angle (0.69813168048858643 radians).
 * Precompute this invariant rotation instead of linking runtime sin/cos. */
#define CAMERA_TILT_SIN 0.64278757572174072f
#define CAMERA_TILT_COS 0.76604443788528442f
#define RAD 57.295779513082320877f
static int arm_finitef(float x) { return x == x && x <= 3.402823466e38F && x >= -3.402823466e38F; }
static int active(const ArmController *c) {
    return c->state == ARM_ARMING || c->state == ARM_READY || c->state == ARM_MOVING ||
           c->state == ARM_AT_TARGET || c->state == ARM_RETURNING || c->state == ARM_SEQUENCE_DONE;
}
static void event(ArmController *c, const char *kind, const char *detail) {
    if (c->io.event) c->io.event(c->io.ctx, kind, detail);
}
const char *arm_state_name(ArmState s) {
    static const char *names[] = {"DISARMED", "ARMING", "READY", "MOVING", "AT_TARGET", "RETURNING", "STOPPED", "FAULT", "SEQUENCE_DONE", "HOMING", "STANDBY"};
    return (unsigned)s < 11 ? names[s] : "FAULT";
}
static void set_state(ArmController *c, ArmState s) { c->state = s; event(c, "STATE", arm_state_name(s)); }
void arm_init(ArmController *c, const ArmConfig *cfg, const ArmIO *io, uint32_t now) {
    memset(c, 0, sizeof(*c)); c->config = *cfg; c->io = *io;
    c->now = c->heartbeat_at = now; c->state = ARM_DISARMED; c->fault = "NONE";
}
void arm_pack_i32(int32_t value, uint8_t out[4]) {
    uint32_t bits = (uint32_t)value; unsigned i;
    for (i = 0; i < 4; ++i) out[i] = (uint8_t)(bits >> (8u * i));
}
int arm_decode_encoder(const ArmConfig *cfg, const uint8_t data[8], int64_t *v) {
    unsigned width = cfg->encoder_format == ARM_ENCODER_SIGNED56 ? 7 : 4;
    unsigned i; uint64_t u = 0, sign;
    if (!v || data[0] != 0x92 || cfg->encoder_offset < 1 || cfg->encoder_offset + width > 8) return 0;
    for (i = 0; i < width; ++i) u |= (uint64_t)data[cfg->encoder_offset + i] << (i * 8u);
    sign = (uint64_t)1 << (width * 8u - 1u);
    *v = (u & sign) ? -(int64_t)(((uint64_t)1 << (width * 8u)) - u) : (int64_t)u;
    return 1;
}
int arm_ik(float x, float y, float z, float q[4]) {
    float cy, cz, X, Y, Z, R, D, ca, cb, phi, alpha, beta, t1, t2;
    if (!arm_finitef(x) || !arm_finitef(y) || !arm_finitef(z) || fabsf(x) > 3000 || fabsf(y) > 3000 || z <= 0 || z > 3000) return 0;
    cy = 190.0f - y; cz = z - 180.0f;
    X = x; Y = 31.21f + cy*CAMERA_TILT_COS - cz*CAMERA_TILT_SIN;
    Z = 247.03f + cy*CAMERA_TILT_SIN + cz*CAMERA_TILT_COS;
    R = sqrtf(X*X + Z*Z); Y += 225.0f; D = sqrtf(R*R + Y*Y);
    /* Keep away from fully folded/extended singular configurations. */
    if (!arm_finitef(D) || D <= 100.5f || D >= 699.5f) return 0;
    ca = (400.0f*400.0f + D*D - 300.0f*300.0f)/(800.0f*D);
    cb = (400.0f*400.0f + 300.0f*300.0f - D*D)/240000.0f;
    if (ca > 1) ca=1;
    if (ca < -1) ca=-1;
    if (cb > 1) cb=1;
    if (cb < -1) cb=-1;
    phi=atan2f(R,Y)*RAD; alpha=acosf(ca)*RAD; beta=acosf(cb)*RAD;
    t1=phi-alpha; t2=t1+180.0f-beta;
    q[0]=atan2f(X,Z)*RAD; q[1]=t1+22.82f; q[2]=180.0f-beta-152.82f; q[3]=180.0f-t2;
    return arm_finitef(q[0]) && arm_finitef(q[1]) && arm_finitef(q[2]) && arm_finitef(q[3]);
}
static int valid_config(const ArmConfig *p) {
    unsigned i, width = p->encoder_format == ARM_ENCODER_SIGNED56 ? 7 : 4;
    if (!p->protocol_confirmed || p->control_mode > ARM_CONTROL_FEEDBACK ||
        !p->stop_opcode || !p->reply_timeout_ms || !p->heartbeat_timeout_ms || !p->poll_ms) return 0;
    if (p->control_mode==ARM_CONTROL_FEEDBACK && (p->encoder_offset < 1 || p->encoder_offset+width > 8 ||
        p->encoder_format > ARM_ENCODER_SIGNED32 || !arm_finitef(p->speed_deg_s) ||
        p->speed_deg_s <= 0 || p->speed_deg_s > 15 || !arm_finitef(p->segment_deg) || p->segment_deg <= 0 || p->segment_deg > 2 ||
        !arm_finitef(p->arrival_tolerance_deg) || p->arrival_tolerance_deg <= 0 || p->arrival_tolerance_deg>=p->segment_deg ||
        !p->segment_timeout_ms)) return 0;
    for (i=0;i<4;++i) if (!arm_finitef(p->counts_per_degree[i]) || p->counts_per_degree[i]<=0 ||
        (p->direction[i]!=1 && p->direction[i]!=-1) || !arm_finitef(p->min_delta_deg[i]) || !arm_finitef(p->max_delta_deg[i]) ||
        p->min_delta_deg[i]>=p->max_delta_deg[i] || p->min_delta_deg[i]>0 || p->max_delta_deg[i]<0 ||
        p->bus[i]<1 || p->bus[i]>2 || p->id[i]>0x7ff) return 0;
    return 1;
}
const char *arm_startup_home(ArmController *c, uint32_t now) {
    if (c->state!=ARM_DISARMED || c->diagnostic || c->startup_started) return "BAD_STATE";
    if (!valid_config(&c->config)) return "PROTOCOL_UNCONFIRMED";
    c->startup_started=1; c->now=now; c->motion_at=now;
    c->original_stage=0; c->original_sent_at=now; c->original_delay_ms=5000;
    set_state(c,ARM_HOMING); return 0;
}
const char *arm_arm(ArmController *c, uint32_t now) {
    if (c->state == ARM_DISARMED) return "REFERENCE_REQUIRED";
    if (c->state != ARM_STANDBY || c->diagnostic) return "BAD_STATE";
    if (!valid_config(&c->config)) return "PROTOCOL_UNCONFIRMED";
    c->now=c->heartbeat_at=now; c->pending=0; c->baseline_valid=0; c->feedback_mask=0;
    c->commanded_valid=0; c->waypoint_chain=0; c->waypoint_active=0; c->waypoint_reference=0;
    c->scan_axis=0; c->poll_at=now-c->config.poll_ms; c->segment_at=now; c->settled_scans=0; c->fault="NONE";
    set_state(c, ARM_ARMING); return 0;
}
const char *arm_standby(ArmController *c, uint32_t now) {
    if ((c->state!=ARM_READY && c->state!=ARM_STANDBY) || c->diagnostic) return "BAD_STATE";
    c->now=now; c->pending=0; c->feedback_mask=0; c->segment_active=0; c->send_busy=0;
    set_state(c,ARM_STANDBY); return 0;
}
const char *arm_read_encoders(ArmController *c, uint32_t now) {
    if ((c->state!=ARM_DISARMED && c->state!=ARM_STANDBY) || c->diagnostic) return "BAD_STATE";
    c->now=now; c->diagnostic=1; c->pending=0; c->scan_axis=0; c->feedback_mask=0;
    c->poll_at=now-c->config.poll_ms; return 0;
}
static void cancel(ArmController *c) {
    if (c->config.protocol_confirmed && c->io.stop_all) c->io.stop_all(c->io.ctx);
    c->pending=0; c->segment_active=0; c->baseline_valid=0; c->send_busy=0; c->diagnostic=0;
    c->original_stage=0;
    c->commanded_valid=0; c->waypoint_chain=0; c->waypoint_active=0;
    c->waypoint_reference=0; c->waypoint_waiting=0;
}
void arm_stop(ArmController *c, const char *why, uint32_t now) {
    c->now=now; cancel(c); c->fault=why; set_state(c, ARM_STOPPED);
}
void arm_fail(ArmController *c, const char *why, uint32_t now) {
    if (c->diagnostic) {
        /* A read-only probe never issues motor STOP or changes the idle state. */
        c->now=now; c->pending=0; c->diagnostic=0; c->send_busy=0;
        c->fault=!strcmp(why,"CAN_REPLY_TIMEOUT") ? "FEEDBACK_TIMEOUT" : why;
        event(c,"FAULT",c->fault); return;
    }
    if (c->state==ARM_FAULT) return;
    c->now=now; cancel(c); c->fault=why; set_state(c, ARM_FAULT); event(c,"FAULT",why);
}
void arm_disarm(ArmController *c, uint32_t now) {
    c->now=now; cancel(c); c->fault="NONE"; set_state(c, ARM_DISARMED);
}
void arm_heartbeat(ArmController *c, uint32_t now) { c->heartbeat_at=now; }
static void start_motion(ArmController *c, ArmState s, uint32_t now) {
    /* Finish any outstanding idle feedback request before starting a fresh scan. */
    c->segment_active=0; c->command_axis=4; c->scan_axis=0; c->settled_scans=0;
    c->original_stage=0; c->original_delay_ms=0; c->original_sent_at=now;
    c->waypoint_active=0; c->waypoint_reference=0; c->waypoint_waiting=0;
    c->poll_at=now-c->config.poll_ms; c->segment_at=now; c->motion_at=now; set_state(c,s);
}
const char *arm_move(ArmController *c, float x, float y, float z, uint32_t now) {
    float q[4]; unsigned i; int64_t targets[4];
    if (c->state!=ARM_READY || (c->config.control_mode==ARM_CONTROL_FEEDBACK && !c->baseline_valid)) return "BAD_STATE";
    if (!arm_ik(x,y,z,q)) return "UNREACHABLE";
    for (i=0;i<4;++i) {
        double delta;
        if (q[i]<c->config.min_delta_deg[i] || q[i]>c->config.max_delta_deg[i]) return "JOINT_LIMIT";
        if (c->config.control_mode==ARM_CONTROL_FEEDBACK &&
            fabs((double)(c->position[i]-c->baseline[i])) > c->config.arrival_tolerance_deg*c->config.counts_per_degree[i]) return "NOT_OBSERVATION_POSE";
        delta=(double)q[i]*c->config.counts_per_degree[i]*c->config.direction[i];
        if (delta>INT32_MAX || delta<INT32_MIN) return "ENCODER_RANGE";
        /* Both modes use checked signed integers, avoiding the old float-to-uint32 wrap bug. */
        c->original_counts[i]=(int32_t)(delta>=0 ? delta+0.5 : delta-0.5);
        targets[i]=c->baseline[i]+c->original_counts[i];
    }
    c->original_turn=q[0]>=0 ? 1 : 0;
    memcpy(c->goal,targets,sizeof(targets)); start_motion(c,ARM_MOVING,now); return 0;
}
const char *arm_return(ArmController *c, uint32_t now) {
    if (c->waypoint_chain) return "WAYPOINT_CHAIN_ACTIVE";
    if (c->config.control_mode==ARM_CONTROL_ORIGINAL) {
        if (c->state!=ARM_SEQUENCE_DONE) return "BAD_STATE";
        start_motion(c,ARM_RETURNING,now); return 0;
    }
    if (c->state!=ARM_AT_TARGET || !c->baseline_valid) return "BAD_STATE";
    memcpy(c->goal,c->baseline,sizeof(c->goal)); start_motion(c,ARM_RETURNING,now); return 0;
}
const char *arm_waypoint(ArmController *c, const float q[4], unsigned reference, uint32_t now) {
    unsigned i; int64_t target[4];
    if ((c->state!=ARM_READY && c->state!=ARM_SEQUENCE_DONE && c->state!=ARM_AT_TARGET) ||
        !c->commanded_valid || c->diagnostic ||
        (c->config.control_mode==ARM_CONTROL_FEEDBACK && !c->baseline_valid)) return "BAD_STATE";
    if (!q || reference>1u) return "BAD_ARGUMENT";
    for(i=0;i<4;++i) {
        double delta; int64_t counts;
        float lo=i ? c->config.min_delta_deg[i] : ARM_WAYPOINT_BASE_MIN_DEG;
        float hi=i ? c->config.max_delta_deg[i] : ARM_WAYPOINT_BASE_MAX_DEG;
        if (!arm_finitef(q[i])) return "BAD_ARGUMENT";
        if (reference && q[i]!=0.0f) return "REFERENCE_NOT_ZERO";
        if (q[i]<lo || q[i]>hi) return "JOINT_LIMIT";
        delta=(double)q[i]*c->config.counts_per_degree[i]*c->config.direction[i];
        if (delta>INT32_MAX || delta<INT32_MIN) return "ENCODER_RANGE";
        counts=(int64_t)(delta>=0 ? delta+0.5 : delta-0.5);
        if ((counts>0 && c->baseline[i]>INT64_MAX-counts) ||
            (counts<0 && c->baseline[i]<INT64_MIN-counts)) return "ENCODER_RANGE";
        target[i]=c->baseline[i]+counts;
    }
    memcpy(c->goal,target,sizeof(target)); start_motion(c,ARM_MOVING,now);
    c->waypoint_active=1; c->waypoint_chain=1; c->waypoint_reference=(uint8_t)reference;
    return 0;
}
static int send(ArmController *c, unsigned axis, uint8_t opcode, int32_t delta) {
    uint8_t d[8]={0}; int result;
    d[0]=opcode;
    if (opcode==0xa8) {
        unsigned speed=(unsigned)(c->config.speed_deg_s*c->config.counts_per_degree[axis]/100.0f);
        if (speed<1) speed=1;
        if (speed>500) speed=500;
        d[2]=(uint8_t)speed; d[3]=(uint8_t)(speed>>8); arm_pack_i32(delta,d+4);
    }
    result=c->io.send(c->io.ctx,c->config.bus[axis],c->config.id[axis],d);
    if (result<0) { arm_fail(c,"CAN_SEND_ERROR",c->now); return 0; }
    if (result==0) {
        if (!c->send_busy) { c->send_busy=1; c->busy_at=c->now; }
        else if ((uint32_t)(c->now-c->busy_at)>c->config.reply_timeout_ms) arm_fail(c,"CAN_BUSY_TIMEOUT",c->now);
        return 0;
    }
    c->send_busy=0; c->pending=1; c->pending_axis=(uint8_t)axis; c->pending_opcode=opcode; c->sent_at=c->now;
    return 1;
}
static int send_original(ArmController *c, unsigned axis, const uint8_t data[8]) {
    int result=c->io.send(c->io.ctx,c->config.bus[axis],c->config.id[axis],data);
    if (result<0) { arm_fail(c,"CAN_SEND_ERROR",c->now); return 0; }
    if (result==0) {
        /* A busy mailbox has not accepted a frame. Retrying enqueue is not retransmission. */
        if (!c->send_busy) { c->send_busy=1; c->busy_at=c->now; }
        else if ((uint32_t)(c->now-c->busy_at)>c->config.reply_timeout_ms) arm_fail(c,"CAN_BUSY_TIMEOUT",c->now);
        return 0;
    }
    c->send_busy=0;
    /* The original program did not wait for a motor response. */
    return 1;
}
/* Both motion modes use the same double-precision common-fraction rounding.
 * Share the calculation without changing each mode's timing or completion. */
static void compute_segment(ArmController *c, const int64_t *from, double step) {
    unsigned i; double maxdeg=0, factor;
    for(i=0;i<4;++i) {
        double d=fabs((double)(c->goal[i]-from[i]))/c->config.counts_per_degree[i];
        if (d>maxdeg) maxdeg=d;
    }
    factor=maxdeg>step ? step/maxdeg : 1.0;
    for(i=0;i<4;++i) {
        double d=(double)(c->goal[i]-from[i])*factor;
        c->segment[i]=from[i]+(int64_t)(d>=0 ? d+0.5 : d-0.5);
    }
}
static void waypoint_original_tick(ArmController *c) {
    if (c->waypoint_waiting) {
        if ((uint32_t)(c->now-c->waypoint_sent_at)<ARM_WAYPOINT_WAIT_MS) return;
        c->waypoint_waiting=0; c->segment_active=0;
        if (!memcmp(c->commanded,c->goal,sizeof(c->goal))) {
            ArmState next=c->waypoint_reference ? ARM_READY : ARM_SEQUENCE_DONE;
            if (c->waypoint_reference) c->waypoint_chain=0;
            c->waypoint_active=0; c->waypoint_reference=0;
            set_state(c,next); event(c,"DONE",arm_state_name(next)); return;
        }
    }
    if (!c->segment_active) {
        compute_segment(c,c->commanded,ARM_WAYPOINT_STEP_DEG);
        c->segment_active=1; c->command_axis=0;
    }
    if (c->command_axis<4) {
        unsigned axis=c->command_axis;
        int64_t delta=c->segment[axis]-c->commanded[axis];
        uint8_t data[8]={0xa8,0x00,0xf4,0x01,0,0,0,0};
        if (delta>INT32_MAX || delta<INT32_MIN) { arm_fail(c,"ENCODER_RANGE",c->now); return; }
        arm_pack_i32((int32_t)delta,data+4);
        if (delta==0 || send_original(c,axis,data)) {
            c->commanded[axis]=c->segment[axis]; ++c->command_axis;
        }
        if (c->command_axis<4 || c->state!=ARM_MOVING) return;
        /* Count the settle interval after the final axis was accepted. */
        c->waypoint_waiting=1; c->waypoint_sent_at=c->now;
    }
}
static void startup_tick(ArmController *c) {
    /* Original Core/Src/main.c: arm_1_init, arm_2_init, arm_3_init,
     * arm_base_init (two frames). Startup elbow direction differs from RETURN.
     * These are positioning commands plus waits, not measured homing. */
    static const uint8_t order[5]={1,2,3,0,0};
    static const uint32_t wait[5]={0,3000,1500,3000,1500};
    static const uint8_t data[5][8]={
        {0xa6,0x00,0xf4,0x01,0xe0,0xa5,0x01,0x00},
        {0xa6,0x01,0xf4,0x01,0x40,0xad,0x12,0x00},
        {0xa6,0x01,0xf4,0x01,0x00,0x00,0x00,0x00},
        {0xa6,0x00,0xf4,0x01,0x40,0x19,0x01,0x00},
        {0xa6,0x01,0xf4,0x01,0x00,0x00,0x00,0x00}
    };
    if ((uint32_t)(c->now-c->motion_at)>20000u) { arm_fail(c,"HOMING_TIMEOUT",c->now); return; }
    while ((uint32_t)(c->now-c->original_sent_at)>=c->original_delay_ms) {
        unsigned stage=c->original_stage;
        if (stage>=5) { set_state(c,ARM_STANDBY); return; }
        if (!send_original(c,order[stage],data[stage])) return;
        c->original_sent_at=c->now; c->original_delay_ms=wait[stage]; ++c->original_stage;
    }
}
static void original_tick(ArmController *c) {
    static const uint8_t move_order[4]={0,2,3,1};
    static const uint32_t move_wait[4]={1000,1,4000,10000};
    static const uint8_t reset_order[4]={1,2,3,0};
    static const uint32_t reset_wait[4]={1000,1,1,10000};
    static const uint8_t reset_data[4][8]={
        {0xa6,0x00,0xf4,0x01,0xe0,0xa5,0x01,0x00},
        {0xa6,0x00,0xf4,0x01,0x40,0xad,0x12,0x00},
        {0xa6,0x01,0xf4,0x01,0x00,0x00,0x00,0x00},
        {0xa6,0x00,0xf4,0x01,0x00,0x00,0x00,0x00}
    };
    unsigned stage=c->original_stage, axis; uint8_t data[8]={0xa8,0x00,0xf4,0x01,0,0,0,0};
    if (c->state==ARM_ARMING) {
        /* The reference follows the completed startup/RETURN sequence, not measured encoders. */
        memset(c->baseline,0,sizeof(c->baseline)); memset(c->commanded,0,sizeof(c->commanded));
        c->commanded_valid=1;
        set_state(c,ARM_READY); event(c,"DONE","READY"); return;
    }
    if (c->state!=ARM_MOVING && c->state!=ARM_RETURNING) return;
    if ((uint32_t)(c->now-c->original_sent_at)<c->original_delay_ms) return;
    if (stage>=4) {
        ArmState next=c->state==ARM_MOVING ? ARM_SEQUENCE_DONE : ARM_READY;
        memcpy(c->commanded,c->state==ARM_MOVING ? c->goal : c->baseline,sizeof(c->commanded));
        c->commanded_valid=1;
        set_state(c,next); event(c,"DONE",arm_state_name(next)); return;
    }
    if (c->state==ARM_MOVING) {
        axis=move_order[stage]; arm_pack_i32(c->original_counts[axis],data+4);
    } else {
        axis=reset_order[stage]; memcpy(data,reset_data[stage],8);
        if (stage==3) data[1]=c->original_turn;
    }
    if (send_original(c,axis,data)) {
        c->original_delay_ms=c->state==ARM_MOVING ? move_wait[stage] : reset_wait[stage];
        c->original_sent_at=c->now; ++c->original_stage;
    }
}
void arm_can_rx(ArmController *c, uint8_t bus, uint16_t id, const uint8_t *d, uint8_t dlc, uint32_t now) {
    unsigned a; int64_t value;
    if (!c->pending || !d || dlc!=8) return;
    a=c->pending_axis;
    if (bus!=c->config.bus[a] || id!=c->config.id[a] || d[0]!=c->pending_opcode) return;
    if (c->pending_opcode==0x92) {
        if (!arm_decode_encoder(&c->config,d,&value)) { arm_fail(c,"ENCODER_FORMAT",now); return; }
        c->position[a]=value; c->feedback_mask|=(uint8_t)(1u<<a);
        memcpy(c->raw_position[a],d,8);
    }
    /* 0xA8 reply only confirms command processing. It NEVER means arrival. */
    c->pending=0;
}
static int near(ArmController *c, const int64_t *target) {
    unsigned i;
    for(i=0;i<4;++i) if (fabs((double)(c->position[i]-target[i])) >
        c->config.arrival_tolerance_deg*c->config.counts_per_degree[i]) return 0;
    return 1;
}
static int limits_ok(ArmController *c) {
    unsigned i;
    for(i=0;i<4;++i) {
        double d=(double)(c->position[i]-c->baseline[i])/(c->config.counts_per_degree[i]*c->config.direction[i]);
        float lo=(!i && c->waypoint_chain) ? ARM_WAYPOINT_BASE_MIN_DEG : c->config.min_delta_deg[i];
        float hi=(!i && c->waypoint_chain) ? ARM_WAYPOINT_BASE_MAX_DEG : c->config.max_delta_deg[i];
        if (d<lo-1.0 || d>hi+1.0) return 0;
    } return 1;
}
static void plan_segment(ArmController *c) {
    compute_segment(c,c->position,c->config.segment_deg);
    c->command_axis=0; c->segment_active=1; c->segment_at=c->now; c->settled_scans=0;
}
static void scan_complete(ArmController *c) {
    if (c->feedback_mask!=15) { arm_fail(c,"INCOMPLETE_FEEDBACK",c->now); return; }
    if (c->diagnostic) {
        c->diagnostic=0; event(c,"ENCODERS","READ"); event(c,"DONE",arm_state_name(c->state)); return;
    }
    if (c->state==ARM_ARMING) {
        if (c->settled_scans && !near(c,c->baseline)) c->settled_scans=0;
        memcpy(c->baseline,c->position,sizeof(c->baseline));
        if (++c->settled_scans>=3) {
            c->baseline_valid=1; c->commanded_valid=1;
            memcpy(c->commanded,c->baseline,sizeof(c->commanded));
            set_state(c,ARM_READY); event(c,"DONE","READY");
        }
        return;
    }
    if (!limits_ok(c)) { arm_fail(c,"JOINT_LIMIT_FEEDBACK",c->now); return; }
    if (c->state==ARM_READY && !near(c,c->baseline)) { arm_fail(c,"OBSERVATION_DRIFT",c->now); return; }
    if (c->state==ARM_AT_TARGET && !near(c,c->goal)) { arm_fail(c,"TARGET_DRIFT",c->now); return; }
    if (c->state!=ARM_MOVING && c->state!=ARM_RETURNING) return;
    if (near(c,c->goal)) {
        if (++c->settled_scans>=3) {
            ArmState next=(c->state==ARM_RETURNING || (c->waypoint_active && c->waypoint_reference)) ? ARM_READY : ARM_AT_TARGET;
            c->segment_active=0;
            memcpy(c->commanded,c->goal,sizeof(c->commanded)); c->commanded_valid=1;
            if (c->waypoint_active && c->waypoint_reference) c->waypoint_chain=0;
            c->waypoint_active=0; c->waypoint_reference=0;
            set_state(c,next);
            event(c,"DONE",arm_state_name(c->state));
        }
    } else if (!c->segment_active || near(c,c->segment)) {
        plan_segment(c);
    } else c->settled_scans=0;
}
void arm_tick(ArmController *c, uint32_t now) {
    c->now=now;
    /* Boot positioning runs even before Jetson/USB is connected. STOP/CAN faults
     * change state immediately and prevent all subsequent startup frames. */
    if (c->state==ARM_HOMING) { startup_tick(c); return; }
    if (!active(c) && !c->diagnostic) return;
    if (active(c) && (uint32_t)(now-c->heartbeat_at)>c->config.heartbeat_timeout_ms) { arm_fail(c,"HEARTBEAT_TIMEOUT",now); return; }
    if (c->config.control_mode==ARM_CONTROL_FEEDBACK && c->state==ARM_ARMING &&
        (uint32_t)(now-c->segment_at)>c->config.segment_timeout_ms) { arm_fail(c,"BASELINE_UNSTABLE",now); return; }
    if ((c->state==ARM_MOVING || c->state==ARM_RETURNING) && (uint32_t)(now-c->motion_at)>120000u) { arm_fail(c,"MOTION_TIMEOUT",now); return; }
    if (c->config.control_mode==ARM_CONTROL_ORIGINAL && !c->diagnostic) {
        if (c->waypoint_active && c->state==ARM_MOVING) waypoint_original_tick(c);
        else original_tick(c);
        return;
    }
    if (c->pending) {
        if ((uint32_t)(now-c->sent_at)>c->config.reply_timeout_ms) arm_fail(c,"CAN_REPLY_TIMEOUT",now);
        return;
    }
    if ((c->state==ARM_MOVING || c->state==ARM_RETURNING) && c->segment_active &&
        (uint32_t)(now-c->segment_at)>c->config.segment_timeout_ms) { arm_fail(c,"MOTION_TIMEOUT",now); return; }
    if (c->segment_active && c->command_axis<4) {
        unsigned a=c->command_axis; int64_t d=c->segment[a]-c->position[a];
        if (d>INT32_MAX || d<INT32_MIN) { arm_fail(c,"ENCODER_RANGE",now); return; }
        if (d==0 || send(c,a,0xa8,(int32_t)d)) ++c->command_axis;
        return;
    }
    if (c->scan_axis>=4) { c->scan_axis=0; scan_complete(c); c->poll_at=now; return; }
    if (c->scan_axis==0) {
        if ((uint32_t)(now-c->poll_at)<c->config.poll_ms) return;
        c->feedback_mask=0;
    }
    if (send(c,c->scan_axis,0x92,0)) ++c->scan_axis;
}
