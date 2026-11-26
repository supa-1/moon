#include "diag_core.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static DiagCore c;
static unsigned sent,stops,error_event,send_fail,stop_fail,bus_fault;
static uint8_t got_bus[16],got_data[16][8];
static uint16_t got_id[16];
static char output[32000];
static int send_can(void *p,uint8_t bus,uint16_t id,const uint8_t data[8]){
 (void)p;assert(sent<16);got_bus[sent]=bus;got_id[sent]=id;memcpy(got_data[sent],data,8);sent++;return send_fail?-1:1;
}
static void write_line(void *p,const char *line,size_t n){(void)p;assert(strlen(output)+n<sizeof(output));strncat(output,line,n);}
static void snapshot(void *p,uint8_t bus,DiagBusStatus *s){(void)p;(void)bus;memset(s,0,sizeof(*s));s->error_events=error_event;s->esr=bus_fault;}
static int stop(void *p){(void)p;stops++;return !stop_fail;}
static void reset(void){DiagIO io={0,send_can,write_line,snapshot,stop};sent=stops=error_event=send_fail=stop_fail=bus_fault=0;output[0]=0;diag_init(&c,&io,0);}
static void command(uint32_t seq,const char *cmd,uint32_t now){
 char body[90],wire[110];uint16_t crc=0xffff;size_t i;unsigned j;
 sprintf(body,"BPX,1,%lu,%s",(unsigned long)seq,cmd);
 for(i=0;i<strlen(body);i++){crc^=(uint16_t)body[i]<<8;for(j=0;j<8;j++)crc=(uint16_t)((crc&0x8000)?(crc<<1)^0x1021:crc<<1);}
 sprintf(wire,"$%s*%04X\n",body,crc);diag_feed(&c,(const uint8_t*)wire,strlen(wire),now);
}
static void advance(uint32_t start,unsigned elapsed){unsigned t;uint32_t seq=c.last_seq+1;for(t=0;t<=elapsed;t+=250){command(seq++,"HEARTBEAT",start+t);diag_tick(&c,start+t);}}
int main(void){
 static const uint8_t expected[4][8]={
  {0xa6,1,0xf4,1,0x38,0x80,0,0},{0xa6,0,0xf4,1,0x5e,0xe9,0x12,0},
  {0xa6,1,0xf4,1,0x11,0x90,4,0},{0xa6,0,0xf4,1,0x1e,0xa2,0x10,0}};
 static const uint8_t expected_bus[4]={1,1,1,2};static const uint16_t expected_id[4]={0x141,0x142,0x143,0x141};unsigned i;
 reset();diag_tick(&c,100000);command(1,"HELLO",100000);command(2,"STATUS",100000);command(3,"CANSTAT",100000);assert(sent==0&&stops==0&&c.phase==0);
 assert(strstr(output,"MANUAL_A6_HOLD")&&strstr(output,"IDLE"));
 reset();command(1,"INIT",0);advance(0,4750);assert(sent==0);advance(5000,0);
 /* The second advance uses old heartbeat seq numbers: no refresh, but only 250 ms has elapsed. */
 assert(sent==2);assert(!memcmp(got_data[0],expected[0],8)&&!memcmp(got_data[1],expected[1],8));
 reset();command(1,"INIT",0);advance(0,12000);assert(sent==4&&c.phase==2&&stops==0);
 for(i=0;i<4;i++){assert(got_bus[i]==expected_bus[i]&&got_id[i]==expected_id[i]);assert(!memcmp(got_data[i],expected[i],8));}
 assert(strstr(output,"COMMANDS_SENT_POSITION_UNVERIFIED"));command(99,"INIT",12001);diag_tick(&c,12001);assert(sent==4);
 reset();command(1,"INIT",0);diag_tick(&c,1600);assert(sent==0&&c.phase==3&&!stops);
 reset();command(1,"INIT",0);advance(0,5000);diag_tick(&c,6600);assert(sent==2&&stops==1&&c.phase==3);
 reset();command(1,"INIT",0);command(2,"STOP",1);diag_tick(&c,10000);assert(!sent&&stops==1&&c.phase==3);
 reset();command(1,"INIT",0);advance(0,5000);diag_disconnect(&c);diag_tick(&c,8000);assert(sent==2&&stops==1&&c.phase==3);
 reset();command(1,"INIT",0);advance(0,5000);error_event++;command(30,"HEARTBEAT",5100);diag_tick(&c,5100);assert(sent==2&&stops==1&&c.phase==3);
 reset();send_fail=1;command(1,"INIT",0);advance(0,5000);assert(sent==1&&stops==1&&c.phase==3);diag_tick(&c,5100);assert(sent==1);
 reset();command(1,"INIT",0);c.rx_dropped++;diag_tick(&c,1);assert(!sent&&c.phase==3);
 reset();command(1,"INIT",0xfffff000u);advance(0xfffff000u,12000);assert(sent==4&&c.phase==2);
 reset();{const char *bad="$BPX,1,1,INIT*0000\n";diag_feed(&c,(const uint8_t*)bad,strlen(bad),0);diag_tick(&c,5000);assert(!sent&&c.phase==0);}
 reset();command(1,"JSET",0);command(2,"ARM",0);diag_tick(&c,5000);assert(!sent&&c.phase==0);
 reset();command(1,"INIT",0);advance(0,12000);assert(sent==4&&c.phase==2);
 command(100,"REARM",12001);assert(c.phase==0&&stops==0&&sent==4&&!c.motion_sent);
 diag_tick(&c,20000);assert(sent==4);command(101,"INIT",20000);advance(20000,12000);assert(sent==8&&c.phase==2);
 for(i=0;i<4;i++)assert(!memcmp(got_data[i+4],expected[i],8));
 reset();command(1,"INIT",0);advance(0,5000);command(100,"REARM",5001);assert(c.phase==1&&stops==0);command(101,"STOP",5002);command(102,"REARM",5003);diag_tick(&c,15000);assert(c.phase==0&&sent==2&&stops==1);
 reset();command(1,"INIT",0);diag_tick(&c,1600);command(100,"REARM",1601);assert(c.phase==0&&stops==0);
 reset();stop_fail=1;command(1,"INIT",0);command(2,"STOP",1);assert(c.phase==3&&strstr(output,"STOP_SEND_FAILED"));command(2,"INIT",1);assert(sent==0);
 reset();bus_fault=4;command(1,"REARM",0);assert(c.phase==3&&strstr(output,"CAN_NOT_HEALTHY"));bus_fault=0;command(2,"REARM",1);assert(c.phase==0);
 reset();command(10,"REARM",0);command(10,"REARM",1);assert(stops==0&&strstr(output,"REPLAY"));
 reset();command(1,"INIT",0);advance(0,12000);diag_disconnect(&c);assert(c.phase==2&&stops==0);
 reset();command(1,"REARM",0);diag_disconnect(&c);assert(c.phase==0&&stops==0);
 reset();command(1,"PARK",0);advance(0,8000);assert(sent==4&&c.phase==2&&strstr(output,"PARK_SENT_POSITION_UNVERIFIED"));
 {static const uint8_t park[4][8]={{0xa6,1,0xf4,1,0xee,0x2c,0x10,0},{0xa6,0,0xf4,1,1,0x6a,5,0},{0xa6,1,0xf4,1,0x3f,0x59,0x11,0},{0xa6,0,0xf4,1,0x37,0xb8,0x11,0}};
  static const uint8_t bs[4]={2,1,1,1};static const uint16_t is[4]={0x141,0x143,0x142,0x141};
  for(i=0;i<4;i++){assert(!memcmp(got_data[i],park[i],8));assert(got_bus[i]==bs[i]&&got_id[i]==is[i]);}}
 command(100,"REARM",8001);command(101,"INIT",9000);advance(9000,12000);assert(sent==8&&c.phase==2);
 for(i=0;i<4;i++)assert(!memcmp(got_data[i+4],expected[i],8));
 reset();command(1,"PARK",0);diag_tick(&c,0);assert(sent==1);command(2,"REARM",1);assert(c.phase==1);command(3,"STOP",2);command(4,"REARM",3);diag_tick(&c,10000);assert(sent==1&&c.phase==0);
 reset();command(1,"PARK",0);diag_tick(&c,0);diag_tick(&c,1600);assert(sent==1&&c.phase==3&&stops==1);
 reset();bus_fault=0x00080000u;command(1,"REARM",0);assert(c.phase==0&&stops==0);command(2,"INIT",1);advance(1,12000);assert(sent==4&&c.phase==2&&stops==0);
 command(100,"PARK",12002);advance(12002,8000);assert(sent==8&&c.phase==2&&stops==0);command(200,"REARM",21000);assert(c.phase==0&&stops==0);diag_disconnect(&c);assert(stops==0);
 reset();bus_fault=1;command(1,"INIT",0);assert(c.phase==3&&strstr(output,"CANSTAT")&&strstr(output,"CAN_NOT_HEALTHY"));
 puts("PASS: INIT/PARK exact frames/order/buses, repeat without reset, cancellation, CRC/replay, CAN/heartbeat/disconnect faults; no unload commands.");return 0;
}
