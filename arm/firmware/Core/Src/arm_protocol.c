#include "arm_protocol.h"
#include <string.h>
#include <stdarg.h>
#include <limits.h>
#include <stdlib.h>
#include <math.h>

/* Only the fixed BPX wire formats below are supported: strings, unsigned
 * decimal (%u/%lu), and unsigned hex (%02X/%04X). Keep snprintf's required
 * length and truncated-NUL semantics without linking a general printf engine.
 * Numeric parsing and all controller arithmetic remain unchanged. */
static void bpx_putc(char *out,size_t capacity,size_t *length,char ch) {
    if(capacity && *length<capacity-1) out[*length]=ch;
    ++*length;
}
static int bpx_snprintf(char *out,size_t capacity,const char *format,...) {
    va_list args; size_t length=0; int valid=1;
    va_start(args,format);
    while(*format) {
        unsigned width=0,base=10,n=0; unsigned long value; char digits[3*sizeof(unsigned long)];
        if(*format!='%') { bpx_putc(out,capacity,&length,*format++); continue; }
        ++format;
        if(*format=='s') {
            const char *s=va_arg(args,const char*); ++format;
            while(*s) bpx_putc(out,capacity,&length,*s++);
            continue;
        }
        if(*format=='0') {
            ++format;
            if(*format<'1' || *format>'9') { valid=0; break; }
            width=(unsigned)(*format++-'0');
        }
        if(*format=='l' && format[1]=='u') { value=va_arg(args,unsigned long); format+=2; }
        else if(*format=='u' || *format=='X') {
            if(*format=='X') base=16;
            value=va_arg(args,unsigned); ++format;
        } else { valid=0; break; }
        do { digits[n++]="0123456789ABCDEF"[value%base]; value/=base; } while(value);
        while(width>n) { bpx_putc(out,capacity,&length,'0'); --width; }
        while(n) bpx_putc(out,capacity,&length,digits[--n]);
    }
    va_end(args);
    if(capacity) out[length<capacity ? length : capacity-1]=0;
    return valid && length<=INT_MAX ? (int)length : -1;
}

uint16_t arm_crc16(const uint8_t *data, size_t n) {
    uint16_t crc=0xffff; size_t i; unsigned j;
    for(i=0;i<n;++i) { crc^=(uint16_t)data[i]<<8; for(j=0;j<8;++j) crc=(uint16_t)((crc&0x8000)?(crc<<1)^0x1021:crc<<1); }
    return crc;
}
static void response(ArmProtocol *p,uint32_t seq,const char *kind,const char *fields) {
    char body[135], line[ARM_FRAME_MAX]; int n,m;
    n=bpx_snprintf(body,sizeof(body),"BPX,1,%lu,%s,%s",(unsigned long)seq,kind,fields);
    if(n<0 || (size_t)n>=sizeof(body)) return;
    m=bpx_snprintf(line,sizeof(line),"$%s*%04X\n",body,(unsigned)arm_crc16((const uint8_t*)body,(size_t)n));
    if(m>0 && (size_t)m<sizeof(line) && p->write) p->write(p->ctx,line,(size_t)m);
}
static void error(ArmProtocol *p,uint32_t seq,const char *code) {
    char fields[100]; bpx_snprintf(fields,sizeof(fields),"%s,%s",code,arm_state_name(p->controller->state)); response(p,seq,"ERR",fields);
}
static int number_u32(const char *s,uint32_t *v) {
    uint32_t n=0; const char *q=s;
    if(!*q) return 0;
    while(*q) { unsigned d=(unsigned char)*q++-'0'; if(d>9 || n>(2147483647u-d)/10u) return 0; n=n*10u+d; }
    *v=n; return 1;
}
static int number_float(const char *s,float *v) {
    char *end; double d; const char *q=s; unsigned digits=0,dots=0;
    if(*q=='-' || *q=='+') ++q;
    while(*q) { if(*q=='.') { if(++dots>1) return 0; } else if(*q>='0' && *q<='9') ++digits; else return 0; ++q; }
    if(!digits) return 0;
    d=strtod(s,&end); if(*end || d!=d || d>3000 || d< -3000) return 0; *v=(float)d; return 1;
}
static int hex(char c) { if(c>='0' && c<='9') return c-'0'; if(c>='A' && c<='F') return c-'A'+10; return -1; }
static void decimal_i64(int64_t value,char out[24]) {
    char digits[24]; unsigned n=0,i=0; uint64_t u=value<0 ? (uint64_t)(-(value+1))+1u : (uint64_t)value;
    do { digits[n++]=(char)('0'+u%10u); u/=10u; } while(u);
    if(value<0) out[i++]='-';
    while(n) out[i++]=digits[--n];
    out[i]=0;
}
static void frame(ArmProtocol *p,char *line,uint32_t now) {
    char *star,*fields[9],*q; unsigned count=0,i; uint16_t crc=0;
    uint32_t seq=0,age,reference=0; const char *err=0,*type; ArmController *c=p->controller; float x,y,z,joints[4];
    if(line[0]!='$') return;
    star=strchr(line,'*'); if(!star || strlen(star+1)!=4) return;
    for(i=0;i<4;++i) { int h=hex(star[1+i]); if(h<0) return; crc=(uint16_t)((crc<<4)|h); }
    if(crc!=arm_crc16((const uint8_t*)line+1,(size_t)(star-line-1))) return;
    *star=0; q=line+1; fields[count++]=q;
    while(*q) { if(*q==',') { *q=0; if(count>=9) return; fields[count++]=q+1; } ++q; }
    if(count<4 || strcmp(fields[0],"BPX") || strcmp(fields[1],"1") || !number_u32(fields[2],&seq) || seq==0) return;
    type=fields[3];
    if(!strcmp(type,"CAPS")) {
        if(count!=4) { error(p,seq,"BAD_ARGUMENT"); return; }
        response(p,seq,"DONE","WAYPOINT_V1"); return;
    }
    if(!strcmp(type,"HELLO") || !strcmp(type,"STATUS")) {
        char status[105];
        if(count!=4) { error(p,seq,"BAD_ARGUMENT"); return; }
        bpx_snprintf(status,sizeof(status),"%s,%lu,%s,%u,%lu",arm_state_name(c->state),(unsigned long)p->active_seq,
                 c->fault,(unsigned)c->config.protocol_confirmed,(unsigned long)p->last_seq);
        response(p,seq,"STATUS",status); return;
    }
    if(strcmp(type,"STOP") && seq<=p->last_seq) { error(p,seq,"REPLAY"); return; }
    if(!strcmp(type,"MOVE")) {
        if(count!=8 || !number_float(fields[4],&x) || !number_float(fields[5],&y) || !number_float(fields[6],&z) || !number_u32(fields[7],&age)) { error(p,seq,"BAD_ARGUMENT"); return; }
        if(age>2000) { error(p,seq,"STALE"); return; }
    } else if(!strcmp(type,"WAYPOINT")) {
        if(count!=9 || !number_u32(fields[8],&reference) || reference>1u) { error(p,seq,"BAD_ARGUMENT"); return; }
        for(i=0;i<4;++i) if(!number_float(fields[4+i],&joints[i])) { error(p,seq,"BAD_ARGUMENT"); return; }
    } else if(count!=4) { error(p,seq,"BAD_ARGUMENT"); return; }
    if(!strcmp(type,"PING")) arm_heartbeat(c,now);
    else if(!strcmp(type,"READ_ENCODERS")) err=arm_read_encoders(c,now);
    else if(!strcmp(type,"ARM")) err=arm_arm(c,now);
    else if(!strcmp(type,"STANDBY")) err=arm_standby(c,now);
    else if(!strcmp(type,"MOVE")) {
        /* Camera Y/Z corrections at the receive boundary; never accumulate them. */
        err=arm_move(c,x,y+ARM_TARGET_Y_OFFSET_MM,z+ARM_TARGET_Z_OFFSET_MM,now);
    }
    else if(!strcmp(type,"RETURN")) err=arm_return(c,now);
    else if(!strcmp(type,"WAYPOINT")) err=arm_waypoint(c,joints,(unsigned)reference,now);
    else if(!strcmp(type,"STOP") || !strcmp(type,"DISARM")) {
        if(p->active_seq) { uint32_t old=p->active_seq; p->active_seq=0; error(p,old,"ABORTED"); }
        if(!strcmp(type,"STOP")) arm_stop(c,"OPERATOR_STOP",now); else arm_disarm(c,now);
    } else { error(p,seq,"BAD_COMMAND"); return; }
    if(err) { error(p,seq,err); return; }
    if(seq>p->last_seq) p->last_seq=seq;
    if(!strcmp(type,"ARM") || !strcmp(type,"MOVE") || !strcmp(type,"RETURN") || !strcmp(type,"WAYPOINT") || !strcmp(type,"READ_ENCODERS")) p->active_seq=seq;
    response(p,seq,"ACK",arm_state_name(c->state));
    if(!strcmp(type,"STOP") || !strcmp(type,"DISARM") || !strcmp(type,"STANDBY")) response(p,seq,"DONE",arm_state_name(c->state));
}
void arm_protocol_init(ArmProtocol *p,ArmController *c,void (*write)(void*,const char*,size_t),void *ctx) {
    memset(p,0,sizeof(*p)); p->controller=c; p->write=write; p->ctx=ctx;
}
void arm_protocol_feed(ArmProtocol *p,const uint8_t *bytes,size_t n,uint32_t now) {
    size_t i;
    for(i=0;i<n;++i) {
        uint8_t ch=bytes[i];
        if(ch=='$') { p->length=0; p->discarding=0; p->line[p->length++]='$'; }
        else if(ch=='\n') {
            if(!p->discarding && p->length) {
                if(p->line[p->length-1]=='\r') --p->length;
                p->line[p->length]=0; frame(p,p->line,now);
            }
            p->discarding=0; p->length=0;
        } else if(ch<32 && ch!='\r') { p->discarding=1; }
        else if(p->length>=ARM_FRAME_MAX-2) p->discarding=1;
        else if(!p->discarding) p->line[p->length++]=(char)ch;
    }
}
void arm_protocol_event(ArmProtocol *p,const char *kind,const char *detail) {
    if(!strcmp(kind,"ENCODERS") && p->active_seq) {
        unsigned i,j; char fields[110], raw[17],value[24]; ArmController *c=p->controller;
        for(i=0;i<4;++i) {
            for(j=0;j<8;++j) bpx_snprintf(raw+2*j,3,"%02X",(unsigned)c->raw_position[i][j]);
            decimal_i64(c->position[i],value);
            bpx_snprintf(fields,sizeof(fields),"%u,%u,%u,%s,%s,%s",i,(unsigned)c->config.bus[i],(unsigned)c->config.id[i],raw,
                     value,c->config.encoder_format==ARM_ENCODER_SIGNED56 ? "SIGNED56" : "SIGNED32");
            response(p,p->active_seq,"ENCODER",fields);
        }
    }
    else if(!strcmp(kind,"DONE") && p->active_seq) { response(p,p->active_seq,"DONE",detail); p->active_seq=0; }
    else if(!strcmp(kind,"FAULT")) {
        uint32_t seq=p->active_seq ? p->active_seq : p->last_seq;
        if(seq) error(p,seq,detail);
        p->active_seq=0;
    }
}
