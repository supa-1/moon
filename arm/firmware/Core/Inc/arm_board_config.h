#ifndef ARM_BOARD_CONFIG_H
#define ARM_BOARD_CONFIG_H
#include "arm_controller.h"

/* Default follows the user's original, already validated motor commands.
 * Setting this switch to 0 is an optional software inhibit, not a required setup step.
 * ORIGINAL does not require encoder replies or A8 acknowledgements.
 * FEEDBACK is opt-in and requires the configured 0x92 reply format/units.
 * Board startup runs the original five A6 frames and waits (~14 seconds).
 * Startup then enters STANDBY indefinitely. ARM opens a session at that pose;
 * it does not repeat startup movement. STOP/DISARM invalidate the reference.
 */
#define ARM_PROTOCOL_CONFIRMED 1
#define ARM_CONTROL_MODE ARM_CONTROL_ORIGINAL
#define ARM_ENCODER_FORMAT ARM_ENCODER_SIGNED56
#define ARM_ENCODER_OFFSET 1
#define ARM_STOP_OPCODE 0x81
static const ArmConfig ARM_BOARD_CONFIG = {
    ARM_PROTOCOL_CONFIRMED, ARM_CONTROL_MODE, ARM_ENCODER_FORMAT, ARM_ENCODER_OFFSET, ARM_STOP_OPCODE,
    {2, 1, 1, 1}, {0x141, 0x141, 0x142, 0x143},
    {3600.0f, 3600.0f, 3600.0f, 1000.0f}, {1, -1, 1, 1},
    /* Software envelope relative to the original observation pose. */
    {-60.0f, -10.0f, -140.0f, -30.0f}, {60.0f, 115.0f, 20.0f, 100.0f},
    5.0f, 0.5f, 0.25f,
    1500, 250, 5000, 100
};
#endif
