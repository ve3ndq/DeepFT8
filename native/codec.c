// Bridge to the pinned ft8_lib. No callsign database or AP information.
#include <string.h>
#include <math.h>
#include "ft8/constants.h"
#include "ft8/message.h"
#include "ft8/encode.h"
#include "ft8/ldpc.h"
#include "ft8/crc.h"

int tones_for(const char *s, uint8_t *tones) {
    ftx_message_t msg = {0};
    if (ftx_message_encode(&msg, NULL, s) != FTX_MESSAGE_RC_OK) return 0;
    ft8_encode(msg.payload, tones);
    return 1;
}

// Keep the actual transmitted bits, including any unresolved callsign hash.
// This is per-thread and consumed immediately after a successful decode.
static _Thread_local char last_text[128];
static _Thread_local uint8_t last_payload[10];

int decoded_tones(const char *text, uint8_t *tones) {
    if (!last_text[0] || strcmp(last_text,text)) return 0;
    ft8_encode(last_payload,tones);
    last_text[0]=0;
    return 1;
}

static int checked(const uint8_t *bits, char *text) {
    uint8_t packed[12] = {0};
    for (int i=0; i<91; ++i) packed[i/8] |= bits[i] << (7-i%8);
    uint16_t crc = ftx_extract_crc(packed);
    packed[9] &= 0xf8;
    packed[10] = 0;
    if (crc != ftx_compute_crc(packed,82) || !memcmp(packed,(uint8_t[10]){0},10)) return 0;
    ftx_message_t msg = {0};
    ftx_message_offsets_t offsets;
    memcpy(msg.payload,packed,10);
    if (ftx_message_decode(&msg,NULL,text,&offsets) != FTX_MESSAGE_RC_OK) return 0;
    if (strlen(text)>=sizeof last_text) return 0;
    memcpy(last_payload,packed,sizeof last_payload);
    strcpy(last_text,text);
    return 1;
}

int ordered(const float *, uint8_t *);
int osd(const float *llr, char *text) {
    uint8_t bits[174];
    return ordered(llr,bits) && checked(bits,text);
}

int recover(float *llr, char *text) {
    uint8_t bits[174];
    int errors;
    bp_decode(llr, 35, bits, &errors);
    return !errors && checked(bits,text);
}

// Alternate the 8-way symbol factors and LDPC parity factors. All messages
// use log P(1)/P(0); subtract each incoming edge to avoid double counting.
// Soft phase-state filter. Emission weights use only the extrinsic parity
// information. The symbol being scored is left out of both recursions.
#define STATES 16
static void propagate(const float *in, const float *e, const float *kernel, float *out) {
    float mass=0;
    memset(out,0,STATES*sizeof(float));
    for (int j=0;j<STATES;j++) {
        float v=in[j]*e[j];
        mass+=v;
        for (int k=0;k<STATES;k++) out[k]+=v*kernel[j*STATES+k];
    }
    for (int j=0;j<STATES;j++) out[j]/=fmaxf(mass,1e-30f);
}

static void update_phase(const float *likelihood, const float *kernel,
                         const float *prior, float *metric) {
    float e[79][STATES]={{0}}, forward[79][STATES], back[79][STATES];
    for (int j=0;j<STATES;j++) forward[0][j]=back[78][j]=1.0f/STATES;
    for (int i=0,s=0;i<79;i++) {
        const float *bank=likelihood+i*8*STATES;
        if (i%36<7) {
            memcpy(e[i],bank+kFT8_Costas_pattern[i%36]*STATES,STATES*sizeof(float));
        } else {
            for (int k=0;k<8;k++) {
                float logp=0;
                for (int b=0;b<3;b++) logp+=(((k>>(2-b))&1)-.5f)*prior[s*3+b];
                float p=expf(.85f*logp);
                for (int j=0;j<STATES;j++) e[i][j]+=p*bank[kFT8_Gray_map[k]*STATES+j];
            }
            s++;
        }
    }
    for (int i=0;i<78;i++) propagate(forward[i],e[i],kernel,forward[i+1]);
    for (int i=78;i>0;i--) propagate(back[i],e[i],kernel,back[i-1]);
    for (int i=0,s=0;i<79;i++) {
        if (i%36<7) continue;
        float avg=0;
        for (int k=0;k<8;k++) {
            float p=0;
            for (int j=0;j<STATES;j++)
                p+=forward[i][j]*back[i][j]*likelihood[(i*8+k)*STATES+j];
            metric[s*8+k]=logf(fmaxf(p,1e-30f));
            avg+=metric[s*8+k]*.125f;
        }
        for (int k=0;k<8;k++) metric[s*8+k]-=avg;
        s++;
    }
}

static int iterate(const float *metric, const float *likelihood, const float *kernel, char *text) {
    float updated[58*8];
    float edge[83][7] = {{0}}, prior[174] = {0}, post[174];
    uint8_t bits[174];
    for (int pass=0; pass<36; ++pass) {
        if (likelihood && pass%4==0) {
            update_phase(likelihood,kernel,prior,updated);
            metric=updated;
        }
        for (int s=0; s<58; ++s) {
            float sums[3][2] = {{0}};
            for (int k=0; k<8; ++k) {
                float v = metric[8*s+kFT8_Gray_map[k]];
                for (int b=0; b<3; ++b)
                    if ((k>>(2-b))&1) v += prior[3*s+b];
                float weight = expf(v);
                for (int b=0; b<3; ++b) sums[b][(k>>(2-b))&1] += weight;
            }
            for (int b=0; b<3; ++b) {
                int i=3*s+b;
                post[i] = logf(sums[b][1]/sums[b][0]);
                bits[i] = post[i]>0;
            }
        }
        float next[174] = {0};
        int failed=0;
        for (int m=0; m<83; ++m) {
            float u[7];
            int count=kFTX_LDPC_Num_rows[m], parity=0;
            for (int j=0; j<count; ++j) {
                int i=kFTX_LDPC_Nm[m][j]-1;
                parity ^= bits[i];
                u[j]=tanhf(.5f*(edge[m][j]-post[i]));
            }
            failed+=parity;
            for (int j=0; j<count; ++j) {
                float p=1;
                for (int k=0; k<count; ++k) if (k!=j) p*=u[k];
                edge[m][j]=.2f*edge[m][j]-.8f*logf((1.00001f+p)/(1.00001f-p));
                next[kFTX_LDPC_Nm[m][j]-1]+=edge[m][j];
            }
        }
        if (!failed) return checked(bits,text);
        for (int i=0; i<174; ++i) prior[i]=fminf(14,fmaxf(-14,next[i]));
    }
    return 0;
}

int joint(const float *metric, char *text) {
    return iterate(metric,NULL,NULL,text);
}

int turbo(const float *likelihood, const float *kernel, char *text) {
    return iterate(NULL,likelihood,kernel,text);
}
