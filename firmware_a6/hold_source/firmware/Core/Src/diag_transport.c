#include "arm_transport.h"
#include "diag_core.h"
#include "diag_config.h"
#include "can.h"
#include "main.h"
#include "usbd_cdc_if.h"
#include <string.h>

#define RX_BYTES 1024u
#define CAN_FRAMES 64u
#define TX_LINES 24u
typedef struct{uint8_t bus,dlc;uint16_t id;uint32_t tick;uint8_t data[8];} RawFrame;
static DiagCore core;
static uint8_t usb_bytes[RX_BYTES];
static volatile uint16_t usb_head,usb_tail;
static volatile uint8_t usb_overflow,can_head,can_tail,usb_done,usb_disconnected;
static volatile uint32_t reset_events,can_errors[2],error_events[2],received[2],can_dropped;
static RawFrame frames[CAN_FRAMES];
static char output[TX_LINES][DIAG_LINE_MAX];
static uint16_t sizes[TX_LINES];
static uint8_t out_head,out_tail,out_pending;

static CAN_HandleTypeDef *handle(uint8_t bus){return bus==1?&hcan1:&hcan2;}
static int send_query(void *ctx,uint8_t bus,uint16_t id,const uint8_t data[8]){
 CAN_TxHeaderTypeDef h={0};uint32_t mailbox,irq;CAN_HandleTypeDef *can;
 (void)ctx;
 /* Restrict CAN to this image's configured axes and fixed command formats. */
 {static const uint8_t buses[4]=INIT_BUSES,frames[4][8]=INIT_FRAMES,park[4][8]=PARK_FRAMES;static const uint16_t ids[4]=INIT_IDS;unsigned i;int match=-1;
  for(i=0;i<4;i++)if(bus==buses[i]&&id==ids[i])match=(int)i;
  if(match<0)return -1;
  if(data[0]==0x81){for(i=1;i<8;i++)if(data[i])return -1;}
  else if(data[0]==0xa6){if(memcmp(data,frames[match],8)&&memcmp(data,park[match],8))return -1;}
  else return -1;
 }
 can=handle(bus);
 if(!HAL_CAN_GetTxMailboxesFreeLevel(can))return 0;
 irq=__get_PRIMASK();__disable_irq();can_tail=can_head;__set_PRIMASK(irq);
 h.StdId=id;h.IDE=CAN_ID_STD;h.RTR=CAN_RTR_DATA;h.DLC=8;
 return HAL_CAN_AddTxMessage(can,&h,(uint8_t*)data,&mailbox)==HAL_OK?1:-1;
}
static void write_line(void *ctx,const char *line,size_t n){
 uint8_t next=(uint8_t)((out_head+1u)%TX_LINES);(void)ctx;
 if(next==out_tail||n>=DIAG_LINE_MAX){core.tx_dropped++;return;}
 memcpy(output[out_head],line,n);sizes[out_head]=(uint16_t)n;out_head=next;
}
static void snapshot(void *ctx,uint8_t bus,DiagBusStatus *out){
 uint32_t irq=__get_PRIMASK();CAN_HandleTypeDef *h=handle(bus);(void)ctx;
 __disable_irq();out->hal_error=can_errors[bus-1]|HAL_CAN_GetError(h);
 out->esr=h->Instance->ESR;out->tsr=h->Instance->TSR;
 out->error_events=error_events[bus-1];out->rx_count=received[bus-1];__set_PRIMASK(irq);
}
static int stop_motors(void *ctx){
 static const uint8_t buses[4]=INIT_BUSES;static const uint16_t ids[4]=INIT_IDS;
 const uint8_t data[8]={0x81,0,0,0,0,0,0,0};unsigned i;int ok=1;(void)ctx;
 HAL_CAN_AbortTxRequest(&hcan1,CAN_TX_MAILBOX0|CAN_TX_MAILBOX1|CAN_TX_MAILBOX2);
 HAL_CAN_AbortTxRequest(&hcan2,CAN_TX_MAILBOX0|CAN_TX_MAILBOX1|CAN_TX_MAILBOX2);
 for(i=0;i<4;i++)if(send_query(0,buses[i],ids[i],data)!=1)ok=0;
 return ok;
}
static int setup(CAN_HandleTypeDef *h,uint32_t bank){
 CAN_FilterTypeDef f={0};f.FilterBank=bank;f.SlaveStartFilterBank=14;
 f.FilterMode=CAN_FILTERMODE_IDMASK;f.FilterScale=CAN_FILTERSCALE_32BIT;
 f.FilterFIFOAssignment=CAN_FILTER_FIFO0;f.FilterActivation=ENABLE;
 if(HAL_CAN_ConfigFilter(h,&f)!=HAL_OK||HAL_CAN_Start(h)!=HAL_OK)return 0;
 if(h->Instance==CAN1){HAL_NVIC_SetPriority(CAN1_TX_IRQn,0,0);HAL_NVIC_EnableIRQ(CAN1_TX_IRQn);HAL_NVIC_SetPriority(CAN1_SCE_IRQn,0,0);HAL_NVIC_EnableIRQ(CAN1_SCE_IRQn);}
 else{HAL_NVIC_SetPriority(CAN2_TX_IRQn,0,0);HAL_NVIC_EnableIRQ(CAN2_TX_IRQn);HAL_NVIC_SetPriority(CAN2_SCE_IRQn,0,0);HAL_NVIC_EnableIRQ(CAN2_SCE_IRQn);}
 return HAL_CAN_ActivateNotification(h,CAN_IT_RX_FIFO0_MSG_PENDING|CAN_IT_TX_MAILBOX_EMPTY|CAN_IT_BUSOFF|CAN_IT_ERROR_WARNING|CAN_IT_ERROR_PASSIVE|CAN_IT_LAST_ERROR_CODE|CAN_IT_ERROR)==HAL_OK;
}
void arm_transport_init(void){
 DiagIO io={0,send_query,write_line,snapshot,stop_motors};diag_init(&core,&io,RCC->CSR);
 if(!setup(&hcan1,0))can_errors[0]=0x80000000u;
 if(!setup(&hcan2,14))can_errors[1]=0x80000000u;
 /* No CAN transmit at boot. Only explicit host INIT permits the four fixed A6 frames. */
}
void arm_transport_usb_receive(const uint8_t *data,uint32_t length){
 uint32_t i;for(i=0;i<length;i++){
  uint16_t next=(uint16_t)((usb_head+1u)%RX_BYTES);
  if(next==usb_tail){usb_overflow=1;return;}
  usb_bytes[usb_head]=data[i];__DMB();usb_head=next;
 }
}
void arm_transport_usb_complete(void){usb_done=1;}
void arm_transport_usb_disconnected(void){usb_disconnected=1;}
void diag_transport_usb_reset(void){reset_events++;}
void HAL_CAN_ErrorCallback(CAN_HandleTypeDef *h){
 unsigned bus=h->Instance==CAN1?0:1;
 can_errors[bus]|=HAL_CAN_GetError(h);error_events[bus]++;
}
void HAL_CAN_RxFifo0MsgPendingCallback(CAN_HandleTypeDef *h){
 CAN_RxHeaderTypeDef header;uint8_t data[8];
 while(HAL_CAN_GetRxFifoFillLevel(h,CAN_RX_FIFO0)){
  uint8_t next=(uint8_t)((can_head+1u)%CAN_FRAMES);unsigned bus=h->Instance==CAN1?0:1;
  if(HAL_CAN_GetRxMessage(h,CAN_RX_FIFO0,&header,data)!=HAL_OK){can_errors[bus]|=HAL_CAN_GetError(h);error_events[bus]++;return;}
  received[bus]++;
  if(header.IDE!=CAN_ID_STD||header.RTR!=CAN_RTR_DATA||header.DLC>8)continue;
  if(next==can_tail){can_dropped++;continue;}
  frames[can_head].bus=(uint8_t)(bus+1);frames[can_head].id=(uint16_t)header.StdId;
  frames[can_head].dlc=(uint8_t)header.DLC;frames[can_head].tick=HAL_GetTick();
  memcpy(frames[can_head].data,data,8);__DMB();can_head=next;
 }
}
void arm_transport_poll(void){
 unsigned budget;uint32_t now=HAL_GetTick();
 core.usb_resets=reset_events;
 if(usb_disconnected){
  uint32_t irq=__get_PRIMASK();__disable_irq();usb_disconnected=0;
  usb_tail=usb_head;can_tail=can_head;out_head=out_tail=out_pending=usb_done=0;__set_PRIMASK(irq);
  diag_disconnect(&core);
 }
 if(usb_overflow){usb_overflow=0;core.rx_dropped++;core.discard=1;}
 {uint32_t irq=__get_PRIMASK();__disable_irq();core.rx_dropped+=can_dropped;can_dropped=0;__set_PRIMASK(irq);}
 for(budget=0;budget<256&&usb_tail!=usb_head;budget++){
  uint8_t b=usb_bytes[usb_tail];usb_tail=(uint16_t)((usb_tail+1u)%RX_BYTES);diag_feed(&core,&b,1,now);
 }
 for(budget=0;budget<CAN_FRAMES&&can_tail!=can_head;budget++){
  RawFrame f=frames[can_tail];can_tail=(uint8_t)((can_tail+1u)%CAN_FRAMES);
  diag_receive(&core,f.bus,f.id,f.dlc,f.data,f.tick);
 }
 diag_tick(&core,now);
 if(out_pending&&usb_done){out_tail=(uint8_t)((out_tail+1u)%TX_LINES);out_pending=0;usb_done=0;}
 if(!out_pending&&out_tail!=out_head){
  uint32_t irq=__get_PRIMASK();uint8_t result;usb_done=0;__disable_irq();
  result=CDC_Transmit_FS((uint8_t*)output[out_tail],sizes[out_tail]);__set_PRIMASK(irq);
  if(result==USBD_OK)out_pending=1;
 }
}
