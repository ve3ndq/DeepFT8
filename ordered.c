// Order-2 reliability-basis search. Pick a single best codeword without
// consulting the CRC. Check the CRC only once, never use it to rank lists.
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "ft8/constants.h"

typedef struct { uint64_t w[3]; } word;
static int get(word v,int i) { return (v.w[i/64]>>(i%64))&1; }
static void flip(word *v,int i) { v->w[i/64]^=UINT64_C(1)<<(i%64); }
static word add(word v,word b) {
    for(int i=0;i<3;i++) v.w[i]^=b.w[i];
    return v;
}

int ordered(const float *llr,uint8_t *bits) {
    word rows[91]={0}, hard={0}, initial={0};
    int order[174],basis[91];
    float cost[22][256],total=0;
    for(int i=0;i<174;i++) {
        if(!isfinite(llr[i])) return 0;
        if(llr[i]>0) flip(&hard,i);
        total+=fabsf(llr[i]);
        int j=i;
        while(j && fabsf(llr[order[j-1]])<fabsf(llr[i])) {
            order[j]=order[j-1];
            j--;
        }
        order[j]=i;
    }
    if(total==0) return 0;
    for(int i=0;i<91;i++) {
        flip(&rows[i],i);
        for(int j=0;j<83;j++)
            if(kFTX_LDPC_generator[j][i/8]&(128>>(i%8))) flip(&rows[i],91+j);
    }
    int rank=0;
    for(int j=0;j<174 && rank<91;j++) {
        int col=order[j],p=rank;
        while(p<91 && !get(rows[p],col)) p++;
        if(p==91) continue;
        word tmp=rows[rank]; rows[rank]=rows[p]; rows[p]=tmp;
        for(int k=0;k<91;k++)
            if(k!=rank && get(rows[k],col)) rows[k]=add(rows[k],rows[rank]);
        basis[rank++]=col;
    }
    if(rank!=91) return 0;
    for(int i=0;i<91;i++) if(get(hard,basis[i])) initial=add(initial,rows[i]);
    for(int i=0;i<22;i++) {
        cost[i][0]=0;
        for(unsigned m=1;m<256;m++) {
            int b=i*8+__builtin_ctz(m);
            cost[i][m]=cost[i][m&(m-1)]+(b<174?fabsf(llr[b]):0);
        }
    }
    float best=total*.16f;
    word winner={0};
    for(int i=-1;i<91;i++) {
        word a=i<0?initial:add(initial,rows[i]);
        for(int j=i;j<91;j++) {
            word v=j==i?a:add(a,rows[j]);
            word delta=add(v,hard);
            float dist=0;
            for(int k=0;k<22 && dist<best;k++)
                dist+=cost[k][(delta.w[k/8]>>(8*(k%8)))&255];
            if(dist<best) { best=dist; winner=v; }
            if(i<0) break;
        }
    }
    for(int i=0;i<174;i++) bits[i]=get(winner,i);
    return (winner.w[0]|winner.w[1]|winner.w[2])!=0;
}
