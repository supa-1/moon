#ifndef DIAG_CORE_H
#define DIAG_CORE_H
#include <stdint.h>
#include <stddef.h>
#define DIAG_LINE_MAX 176
typedef struct { uint32_t hal_error,esr,tsr,error_events,rx_count; } DiagBusStatus;
typedef struct {
 void *ctx;
 int (*send_query)(void*,uint8_t,uint16_t,const uint8_t[8]);
 void (*write)(void*,const char*,size_t);
 void (*snapshot)(void*,uint8_t,DiagBusStatus*);
 int (*stop)(void*);
} DiagIO;
typedef struct {
 DiagIO io;
 uint32_t last_seq,active_seq,heartbeat_at,sent_at,delay_ms,events[2],lost_rx,lost_tx;
 uint32_t usb_resets,usb_disconnects,rx_dropped,tx_dropped,boot_flags;
 uint8_t phase,stage,motion_sent,discard,parking;
 const char *fault;
 uint16_t length; char line[DIAG_LINE_MAX];
} DiagCore;
void diag_init(DiagCore*,const DiagIO*,uint32_t);
void diag_feed(DiagCore*,const uint8_t*,size_t,uint32_t);
void diag_tick(DiagCore*,uint32_t);
void diag_receive(DiagCore*,uint8_t,uint16_t,uint8_t,const uint8_t[8],uint32_t);
void diag_disconnect(DiagCore*);
#endif
