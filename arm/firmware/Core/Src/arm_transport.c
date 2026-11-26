#include "arm_transport.h"
#include "arm_controller.h"
#include "arm_protocol.h"
#include "arm_board_config.h"
#include "can.h"
#include "main.h"
#include "usbd_cdc_if.h"
#include <string.h>

#define RX_SIZE 1024u
#define CAN_QUEUE_SIZE 32u
#define TX_QUEUE_SIZE 16u
static ArmController controller;
static ArmProtocol protocol;
static uint8_t rx_bytes[RX_SIZE];
static volatile uint16_t rx_head,rx_tail;
static volatile uint8_t rx_overflow,can_overflow,can_error,usb_disconnected,tx_complete;
typedef struct { uint8_t bus,dlc; uint16_t id; uint8_t data[8]; } CanFrame;
static CanFrame can_queue[CAN_QUEUE_SIZE];
static volatile uint8_t can_head,can_tail;
static char tx_lines[TX_QUEUE_SIZE][ARM_FRAME_MAX];
static uint16_t tx_lengths[TX_QUEUE_SIZE];
static uint8_t tx_head,tx_tail,tx_pending,tx_overflow;
static uint8_t stop_mask;
static uint8_t stop_failure;
static uint32_t stop_at;

static CAN_HandleTypeDef *bus_handle(uint8_t bus) { return bus==1 ? &hcan1 : &hcan2; }
static int send_can(void *ctx,uint8_t bus,uint16_t id,const uint8_t data[8]) {
    CAN_TxHeaderTypeDef h={0}; uint32_t mailbox; CAN_HandleTypeDef *can=bus_handle(bus);
    (void)ctx;
    if(!HAL_CAN_GetTxMailboxesFreeLevel(can)) return 0;
    h.StdId=id; h.IDE=CAN_ID_STD; h.RTR=CAN_RTR_DATA; h.DLC=8;
    return HAL_CAN_AddTxMessage(can,&h,(uint8_t*)data,&mailbox)==HAL_OK ? 1 : -1;
}
static void flush_stop(void) {
    unsigned i; uint8_t data[8]={ARM_STOP_OPCODE,0,0,0,0,0,0,0};
    for(i=0;i<4;++i) if(stop_mask & (1u<<i)) {
        if(send_can(0,ARM_BOARD_CONFIG.bus[i],ARM_BOARD_CONFIG.id[i],data)==1) stop_mask&=(uint8_t)~(1u<<i);
    }
    if(stop_mask && (uint32_t)(HAL_GetTick()-stop_at)>250) {
        stop_mask=0; stop_failure=1;
        HAL_GPIO_WritePin(LED_R_GPIO_Port,LED_R_Pin,GPIO_PIN_SET);
        arm_fail(&controller,"STOP_SEND_TIMEOUT",HAL_GetTick());
        stop_failure=0;
    }
}
static void stop_all(void *ctx) {
    (void)ctx;
    if(stop_failure) return;
    /* Abort queued motion before placing stops. STOP is idempotent; motion is never retried. */
    HAL_CAN_AbortTxRequest(&hcan1,CAN_TX_MAILBOX0|CAN_TX_MAILBOX1|CAN_TX_MAILBOX2);
    HAL_CAN_AbortTxRequest(&hcan2,CAN_TX_MAILBOX0|CAN_TX_MAILBOX1|CAN_TX_MAILBOX2);
    stop_mask=15; stop_at=HAL_GetTick(); flush_stop();
}
static void write_line(void *ctx,const char *line,size_t length) {
    uint8_t next=(uint8_t)((tx_head+1u)%TX_QUEUE_SIZE); (void)ctx;
    if(next==tx_tail || length>=ARM_FRAME_MAX) { tx_overflow=1; return; }
    memcpy(tx_lines[tx_head],line,length); tx_lengths[tx_head]=(uint16_t)length; tx_head=next;
}
static void controller_event(void *ctx,const char *kind,const char *detail) {
    (void)ctx; arm_protocol_event(&protocol,kind,detail);
}
static int setup_can(CAN_HandleTypeDef *h,uint32_t bank) {
    CAN_FilterTypeDef f={0};
    f.FilterBank=bank; f.SlaveStartFilterBank=14; f.FilterMode=CAN_FILTERMODE_IDMASK;
    f.FilterScale=CAN_FILTERSCALE_32BIT; f.FilterFIFOAssignment=CAN_FILTER_FIFO0; f.FilterActivation=ENABLE;
    if(HAL_CAN_ConfigFilter(h,&f)!=HAL_OK || HAL_CAN_Start(h)!=HAL_OK) return 0;
    if(h->Instance==CAN1) {
        HAL_NVIC_SetPriority(CAN1_TX_IRQn,0,0); HAL_NVIC_EnableIRQ(CAN1_TX_IRQn);
        HAL_NVIC_SetPriority(CAN1_SCE_IRQn,0,0); HAL_NVIC_EnableIRQ(CAN1_SCE_IRQn);
    } else {
        HAL_NVIC_SetPriority(CAN2_TX_IRQn,0,0); HAL_NVIC_EnableIRQ(CAN2_TX_IRQn);
        HAL_NVIC_SetPriority(CAN2_SCE_IRQn,0,0); HAL_NVIC_EnableIRQ(CAN2_SCE_IRQn);
    }
    return HAL_CAN_ActivateNotification(h,CAN_IT_RX_FIFO0_MSG_PENDING|CAN_IT_TX_MAILBOX_EMPTY|CAN_IT_BUSOFF|CAN_IT_ERROR)==HAL_OK;
}
void arm_transport_init(void) {
    ArmIO io={send_can,stop_all,controller_event,0};
    const char *error;
    arm_init(&controller,&ARM_BOARD_CONFIG,&io,HAL_GetTick());
    arm_protocol_init(&protocol,&controller,write_line,0);
    if(!setup_can(&hcan1,0) || !setup_can(&hcan2,14)) { arm_fail(&controller,"CAN_INIT",HAL_GetTick()); return; }
    error=arm_startup_home(&controller,HAL_GetTick());
    if(error) arm_fail(&controller,error,HAL_GetTick());
}
void arm_transport_usb_receive(const uint8_t *data,uint32_t length) {
    uint32_t i;
    for(i=0;i<length;++i) {
        uint16_t next=(uint16_t)((rx_head+1u)%RX_SIZE);
        if(next==rx_tail) { rx_overflow=1; return; }
        rx_bytes[rx_head]=data[i]; __DMB(); rx_head=next;
    }
}
void arm_transport_usb_complete(void) { tx_complete=1; }
void arm_transport_usb_disconnected(void) { usb_disconnected=1; }
void HAL_CAN_RxFifo0MsgPendingCallback(CAN_HandleTypeDef *h) {
    CAN_RxHeaderTypeDef header; uint8_t data[8];
    while(HAL_CAN_GetRxFifoFillLevel(h,CAN_RX_FIFO0)) {
        uint8_t next=(uint8_t)((can_head+1u)%CAN_QUEUE_SIZE);
        if(HAL_CAN_GetRxMessage(h,CAN_RX_FIFO0,&header,data)!=HAL_OK) { can_error=1; return; }
        if(header.IDE!=CAN_ID_STD || header.RTR!=CAN_RTR_DATA || header.DLC!=8) continue;
        if(next==can_tail) { can_overflow=1; continue; }
        can_queue[can_head].bus=h->Instance==CAN1 ? 1 : 2;
        can_queue[can_head].id=(uint16_t)header.StdId; can_queue[can_head].dlc=(uint8_t)header.DLC;
        memcpy(can_queue[can_head].data,data,8); __DMB(); can_head=next;
    }
}
void HAL_CAN_ErrorCallback(CAN_HandleTypeDef *h) { (void)h; can_error=1; }
void arm_transport_poll(void) {
    uint32_t now=HAL_GetTick(); unsigned budget;
    if(usb_disconnected) {
        uint32_t irq=__get_PRIMASK(); __disable_irq();
        usb_disconnected=0; tx_head=tx_tail=tx_pending=tx_complete=0;
        rx_tail=rx_head; can_tail=can_head; protocol.length=0; protocol.discarding=0;
        __set_PRIMASK(irq);
        if(controller.diagnostic) arm_fail(&controller,"USB_DISCONNECTED",now);
        /* Enumeration/reset of USB must not interrupt the independent boot sequence. */
        if(controller.state!=ARM_DISARMED && controller.state!=ARM_STOPPED && controller.state!=ARM_FAULT && controller.state!=ARM_HOMING && controller.state!=ARM_STANDBY)
            arm_fail(&controller,"USB_DISCONNECTED",now);
    }
    if(rx_overflow || can_overflow || can_error || tx_overflow) {
        const char *why=rx_overflow ? "USB_RX_OVERFLOW" : can_overflow ? "CAN_RX_OVERFLOW" : can_error ? "CAN_ERROR" : "USB_TX_OVERFLOW";
        rx_overflow=can_overflow=can_error=tx_overflow=0; arm_fail(&controller,why,now);
    }
    /* Drain bounded batches: even hostile USB traffic cannot starve watchdog/STOP service. */
    for(budget=0;budget<256 && rx_tail!=rx_head;++budget) {
        uint8_t b=rx_bytes[rx_tail]; rx_tail=(uint16_t)((rx_tail+1u)%RX_SIZE);
        arm_protocol_feed(&protocol,&b,1,now);
    }
    for(budget=0;budget<CAN_QUEUE_SIZE && can_tail!=can_head;++budget) {
        CanFrame f=can_queue[can_tail]; can_tail=(uint8_t)((can_tail+1u)%CAN_QUEUE_SIZE);
        arm_can_rx(&controller,f.bus,f.id,f.data,f.dlc,now);
    }
    if(stop_mask) flush_stop();
    arm_tick(&controller,now);
    if(tx_pending && tx_complete) { tx_tail=(uint8_t)((tx_tail+1u)%TX_QUEUE_SIZE); tx_pending=0; tx_complete=0; }
    if(!tx_pending && tx_tail!=tx_head) {
        uint32_t irq; uint8_t result;
        tx_complete=0;
        /* Prevent USB deconfiguration between CDC's class-pointer check and use. */
        irq=__get_PRIMASK(); __disable_irq();
        result=CDC_Transmit_FS((uint8_t*)tx_lines[tx_tail],tx_lengths[tx_tail]);
        __set_PRIMASK(irq);
        if(result==USBD_OK) tx_pending=1;
    }
}
