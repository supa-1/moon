#ifndef ARM_TRANSPORT_H
#define ARM_TRANSPORT_H
#include <stdint.h>
void arm_transport_init(void);
void arm_transport_poll(void);
void diag_transport_usb_reset(void);
void arm_transport_usb_receive(const uint8_t *data, uint32_t length);
void arm_transport_usb_complete(void);
void arm_transport_usb_disconnected(void);
#endif
