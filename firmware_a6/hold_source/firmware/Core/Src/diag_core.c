#include "diag_core.h"
#include "diag_config.h"
#include <string.h>
static const uint8_t buses[4]=INIT_BUSES,order[4]=INIT_ORDER,frames[4][8]=INIT_FRAMES;
static const uint16_t ids[4]=INIT_IDS;
static const uint32_t waits[4]=INIT_WAITS;
static const uint8_t park_order[4]=PARK_ORDER,park_frames[4][8]=PARK_FRAMES;
static const uint32_t park_waits[4]=PARK_WAITS;
static uint16_t crc16(const uint8_t *b,size_t n) {
 uint16_t crc=0xffff;size_t i;unsigned j;
 for(i=0;i<n;i++){crc^=(uint16_t)b[i]<<8;for(j=0;j<8;j++)crc=(uint16_t)((crc&0x8000)?(crc<<1)^0x1021:crc<<1);}
 return crc;
}
static void hex(char *out,uint32_t v,unsigned digits) {
 static const char h[]="0123456789ABCDEF";unsigned i;
 for(i=0;i<digits;i++)out[i]=h[(v>>(4*(digits-1-i)))&15];out[digits]=0;
}
static void number(char *out,uint32_t v) {
 char tmp[11];unsigned n=0,i=0;do{tmp[n++]=(char)('0'+v%10);v/=10;}while(v);
 while(n)out[i++]=tmp[--n];out[i]=0;
}
static void append(char *out,const char *s){strcat(out,s);}
static void field(char *out,uint32_t v){char n[11];number(n,v);append(out,",");append(out,n);}
static void response(DiagCore *c,uint32_t seq,const char *kind,const char *fields) {
 char body[154]="BPX,1,",wire[DIAG_LINE_MAX],n[11],checksum[5];size_t size;
 number(n,seq);append(body,n);append(body,",");append(body,kind);
 if(fields&&*fields){append(body,",");append(body,fields);}
 size=strlen(body);hex(checksum,crc16((const uint8_t*)body,size),4);
 wire[0]='$';memcpy(wire+1,body,size);wire[size+1]='*';memcpy(wire+size+2,checksum,4);wire[size+6]='\n';
 c->io.write(c->io.ctx,wire,size+7);
}
static const char *phase_name(unsigned p){static const char *n[]={"IDLE","WAITING","SENT","FAULT"};return p<4?n[p]:"FAULT";}
static void status(DiagCore *c,uint32_t seq,uint32_t now){
 char f[130]="A6_INIT_ONLY,";append(f,phase_name(c->phase));field(f,now);field(f,c->stage);
 field(f,c->usb_resets);field(f,c->usb_disconnects);field(f,c->rx_dropped);field(f,c->tx_dropped);
 response(c,seq,"STATUS",f);response(c,seq,"DETAIL",c->fault?c->fault:"NONE");
}
static void canstat(DiagCore *c,uint32_t seq,int terminal){
 unsigned bus;for(bus=1;bus<=2;bus++){
  DiagBusStatus b;char fields[130]="",n[11];c->io.snapshot(c->io.ctx,(uint8_t)bus,&b);number(n,bus);append(fields,n);
  field(fields,b.hal_error);field(fields,b.esr);field(fields,b.tsr);field(fields,b.error_events);field(fields,b.rx_count);response(c,seq,"CANSTAT",fields);
 }if(terminal)response(c,seq,"DONE","CANSTAT");
}
static void fail(DiagCore *c,const char *why){
 if(c->motion_sent&&c->io.stop&&!c->io.stop(c->io.ctx))why="STOP_SEND_FAILED";
 c->phase=3;c->fault=why;response(c,c->active_seq?c->active_seq:1,"ERR",why);
}
static int healthy(DiagCore *c,int baseline){
 unsigned i;for(i=0;i<2;i++){DiagBusStatus s;c->io.snapshot(c->io.ctx,(uint8_t)(i+1),&s);
  /* ESR[31:16] are REC/TEC counters, not active fault flags. */
  if((s.esr&0x7u)||(s.hal_error&0x80000000u))return 0;
  if(baseline)c->events[i]=s.error_events;else if(c->events[i]!=s.error_events)return 0;
 }return 1;
}
static void start(DiagCore *c,uint32_t seq,uint32_t now){
 if(c->phase!=0){response(c,seq,"ERR",c->phase==1?"BUSY":"REARM_REQUIRED");return;}
 if(seq<=c->last_seq){response(c,seq,"ERR","REPLAY");return;}
 c->last_seq=seq;c->active_seq=seq;c->heartbeat_at=c->sent_at=now;c->stage=c->motion_sent=0;
 c->lost_rx=c->rx_dropped;c->lost_tx=c->tx_dropped;
 if(!healthy(c,1)){canstat(c,seq,0);fail(c,"CAN_NOT_HEALTHY");return;}
 c->parking=0;c->delay_ms=INIT_INITIAL_WAIT_MS;c->phase=1;response(c,seq,"ACK","WAITING_5_SECONDS");
}
static int u32(const char *s,uint32_t *out){
 uint32_t v=0;unsigned d;if(!*s)return 0;
 while(*s){d=(unsigned)(*s++-'0');if(d>9||v>(2147483647u-d)/10)return 0;v=v*10+d;}
 *out=v;return 1;
}
static int unhex(char h){return h>='0'&&h<='9'?h-'0':h>='A'&&h<='F'?h-'A'+10:-1;}
static void frame(DiagCore *c,char *line,uint32_t now){
 char *star,*fields[4],*p;uint32_t seq;unsigned count=1,i;uint16_t expected=0;
 star=strchr(line,'*');if(line[0]!='$'||!star||strlen(star+1)!=4)return;
 for(i=0;i<4;i++){int h=unhex(star[i+1]);if(h<0)return;expected=(uint16_t)((expected<<4)|h);}
 if(expected!=crc16((const uint8_t*)line+1,(size_t)(star-line-1)))return;
 *star=0;fields[0]=line+1;p=line+1;
 while(*p){if(*p==','){*p=0;if(count>=4)return;fields[count++]=p+1;}p++;}
 if(count!=4||strcmp(fields[0],"BPX")||strcmp(fields[1],"1")||!u32(fields[2],&seq)||!seq)return;
 if(!strcmp(fields[3],"HELLO")){
  char info[110]=DIAG_IDENTITY "," DIAG_CONFIG_HASH ",MANUAL_A6_HOLD";
  field(info,c->last_seq);response(c,seq,"INFO",info);return;
 }
 if(!strcmp(fields[3],"STATUS")){status(c,seq,now);return;}
 if(!strcmp(fields[3],"CANSTAT")){canstat(c,seq,1);return;}
 if(!strcmp(fields[3],"REARM")){
  if(seq<=c->last_seq){response(c,seq,"ERR","REPLAY");return;}
  if(c->phase==1){response(c,seq,"ERR","BUSY_USE_STOP");return;}
  c->last_seq=seq;
  /* State reset must never stop, disable, or release a holding motor. */
  if(!healthy(c,1)){c->phase=3;c->fault="CAN_NOT_HEALTHY";canstat(c,seq,0);response(c,seq,"ERR",c->fault);return;}
  c->active_seq=0;c->stage=0;c->motion_sent=0;c->parking=0;c->fault=0;
  c->lost_rx=c->rx_dropped;c->lost_tx=c->tx_dropped;c->phase=0;
  response(c,seq,"ACK","READY_HOLD_PRESERVED");return;
 }
 if(!strcmp(fields[3],"STOP")){
  /* An explicit STOP is permitted even before any INIT. */
  c->motion_sent=1;fail(c,"USER_STOP");
  response(c,seq,c->fault&&!strcmp(c->fault,"STOP_SEND_FAILED")?"ERR":"ACK",c->fault&&!strcmp(c->fault,"STOP_SEND_FAILED")?"STOP_SEND_FAILED":"STOPPED");return;
 }
 if(!strcmp(fields[3],"HEARTBEAT")){
  if(c->phase==1&&seq>c->last_seq){c->last_seq=seq;c->heartbeat_at=now;}return;
 }
 if(!strcmp(fields[3],"INIT")){start(c,seq,now);return;}
 if(!strcmp(fields[3],"PARK")){
  if(c->phase!=0&&c->phase!=2){response(c,seq,"ERR",c->phase==1?"BUSY":"REARM_REQUIRED");return;}
  if(seq<=c->last_seq){response(c,seq,"ERR","REPLAY");return;}
  c->last_seq=seq;c->active_seq=seq;c->heartbeat_at=c->sent_at=now;
  c->stage=c->motion_sent=0;c->lost_rx=c->rx_dropped;c->lost_tx=c->tx_dropped;
  if(!healthy(c,1)){canstat(c,seq,0);fail(c,"CAN_NOT_HEALTHY");return;}
  c->parking=1;c->delay_ms=0;c->phase=1;response(c,seq,"ACK","PARKING");return;
 }
 response(c,seq,"ERR","A6_INIT_ONLY_COMMAND_REJECTED");
}
void diag_init(DiagCore *c,const DiagIO *io,uint32_t flags){memset(c,0,sizeof(*c));c->io=*io;c->boot_flags=flags;}
void diag_feed(DiagCore *c,const uint8_t *data,size_t size,uint32_t now){
 size_t i;for(i=0;i<size;i++){
  uint8_t ch=data[i];
  if(ch=='$'){c->length=0;c->discard=0;c->line[c->length++]='$';}
  else if(ch=='\n'){
   if(!c->discard&&c->length){if(c->line[c->length-1]=='\r')c->length--;c->line[c->length]=0;frame(c,c->line,now);}
   c->length=0;c->discard=0;
  }else if(ch<32&&ch!='\r')c->discard=1;
  else if(c->length>=DIAG_LINE_MAX-2)c->discard=1;
  else if(!c->discard)c->line[c->length++]=(char)ch;
 }
}
void diag_tick(DiagCore *c,uint32_t now){
 if(c->phase!=1)return;
 if((uint32_t)(now-c->heartbeat_at)>INIT_HEARTBEAT_TIMEOUT_MS){fail(c,"HEARTBEAT_TIMEOUT");return;}
 if(c->rx_dropped!=c->lost_rx||c->tx_dropped!=c->lost_tx){fail(c,"TRANSPORT_DROPPED");return;}
 if(!healthy(c,0)){fail(c,"CAN_ERROR");return;}
 while((uint32_t)(now-c->sent_at)>=c->delay_ms){
  uint8_t axis;unsigned i;char f[80]="J",n[11],h[3];
  const uint8_t *packet;
  if(c->stage>=4){c->phase=2;response(c,c->active_seq,"DONE",c->parking?"PARK_SENT_POSITION_UNVERIFIED":"COMMANDS_SENT_POSITION_UNVERIFIED");return;}
  axis=c->parking?park_order[c->stage]:order[c->stage];packet=c->parking?park_frames[axis]:frames[axis];c->motion_sent=1;
  /* Never retry a motion frame: an attempted send may already have reached a motor. */
  if(c->io.send_query(c->io.ctx,buses[axis],ids[axis],packet)!=1){fail(c,"MOTION_SEND_FAILED");return;}
  number(n,(uint32_t)(axis+1));append(f,n);field(f,buses[axis]);field(f,ids[axis]);append(f,",");
  for(i=0;i<8;i++){hex(h,packet[i],2);append(f,h);}response(c,c->active_seq,"SENT",f);
  c->sent_at=now;c->delay_ms=c->parking?park_waits[c->stage]:waits[c->stage];c->stage++;
 }
}
void diag_receive(DiagCore *c,uint8_t bus,uint16_t id,uint8_t dlc,const uint8_t data[8],uint32_t now){
 /* A6 reply does not prove that the requested physical pose has been reached. */
 (void)c;(void)bus;(void)id;(void)dlc;(void)data;(void)now;
}
void diag_disconnect(DiagCore *c){c->usb_disconnects++;if(c->phase==1)fail(c,"USB_DISCONNECTED");c->length=0;c->discard=0;}
