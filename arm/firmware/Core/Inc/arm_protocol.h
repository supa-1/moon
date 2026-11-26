#ifndef ARM_PROTOCOL_H
#define ARM_PROTOCOL_H
#include "arm_controller.h"
#define ARM_FRAME_MAX 160
/* Applied once to each received MOVE, in camera-coordinate millimetres,
 * before the controller's coordinate transform and inverse kinematics.
 * Jetson sends the unmodified measured coordinates.
 */
#define ARM_TARGET_Y_OFFSET_MM 45.0f
#define ARM_TARGET_Z_OFFSET_MM 40.0f
typedef struct {
    ArmController *controller;
    void (*write)(void *ctx, const char *line, size_t length);
    void *ctx;
    uint32_t last_seq, active_seq;
    char line[ARM_FRAME_MAX];
    size_t length;
    uint8_t discarding;
} ArmProtocol;
void arm_protocol_init(ArmProtocol *p, ArmController *c, void (*write)(void *, const char *, size_t), void *ctx);
void arm_protocol_feed(ArmProtocol *p, const uint8_t *bytes, size_t length, uint32_t now);
void arm_protocol_event(ArmProtocol *p, const char *kind, const char *detail);
uint16_t arm_crc16(const uint8_t *bytes, size_t length);
#endif
