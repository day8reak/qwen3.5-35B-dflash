/* OHOS W2 bridge for the absolute-RoPE packed Draft. The Target owns token verification. */
#define main unused_packed192_replay_main
#include "runner.c"
#undef main
#include "window.h"
#include <time.h>
#include "sidecar.h"
#include "load_mode.h"

enum { PROMPT=1024,ANGLE_ROWS=PROMPT+199+32,VOCAB=248320,MASK_TOKEN=248077 };
typedef struct {unsigned proposals,start,valid;uint64_t shift,prepare,api,commit;} HostTiming;
typedef struct {unsigned position,anchor,count;uint32_t ids[15];} ProposalFrame;
static uint64_t monotonic_ns(void) {
    struct timespec t;REQUIRE(!clock_gettime(CLOCK_MONOTONIC,&t));return (uint64_t)t.tv_sec*1000000000u+(uint64_t)t.tv_nsec;
}
typedef struct {
    Graph graph;DraftMapping mapping;
    Slot *features,*embedding,*cosine,*sine,*start,*valid,*proposals,*top1,*hidden;
    Slot *past[12],*present[12];
    uint16_t *angles[2],*prompt,*next,*noise;
    FILE *embedding_file;
    void *library;
    unsigned history,pending,absolute_end,offers,commits,proposal_slots,catchups,measurements;
    uint64_t embedding_write_ns;HostTiming timing[224];ProposalFrame frames[200];
} WindowDraft;
static size_t cache_bytes(void){return DF192_HEADS*DF192_CAP*DF192_DIM*sizeof(uint16_t);}
static void put(Slot *slot,const void *src,size_t bytes) {
    REQUIRE(slot && slot->bytes==bytes);cpu_access(slot->fd,DMA_BUF_SYNC_START|DMA_BUF_SYNC_WRITE);
    memcpy(slot->data,src,bytes);cpu_access(slot->fd,DMA_BUF_SYNC_END|DMA_BUF_SYNC_WRITE);
}
static int exact_bank(const char *role,const char *prefix) {
    const size_t n=strlen(prefix);
    if(strncmp(role,prefix,n) || strlen(role)!=n+3 || role[n+1]!='_' || role[n+2]<'0' || role[n+2]>'5')return -1;
    if(role[n]!='k' && role[n]!='v')return -1;
    return 2*(role[n+2]-'0')+(role[n]=='v');
}
static void bind_layout(WindowDraft *d,const char *file) {
    FILE *layout=fopen(file,"r");REQUIRE(layout);
    Graph *g=&d->graph;REQUIRE(g->inputs==19 && g->outputs==14);
    unsigned seen[33]={0};
    for(unsigned i=0;i<33;i++) {
        char direction[8],semantic[64],physical[512];unsigned index;
        REQUIRE(fscanf(layout,"%7s%u%63s%511s",direction,&index,semantic,physical)==4);
        int in=!strcmp(direction,"in");REQUIRE(in || !strcmp(direction,"out"));
        REQUIRE(index<(in?19:14));unsigned at=in?index:19+index;REQUIRE(!seen[at]++);
        Slot *s=g->slots+at;REQUIRE(!strcmp(physical,s->name));Slot **slot=NULL;size_t bytes=0;
        OH_NN_DataType type=OH_NN_FLOAT16;int bank=exact_bank(semantic,in?"past_":"present_");
        if(bank>=0){slot=in?&d->past[bank]:&d->present[bank];bytes=cache_bytes();}
        else if(in && !strcmp(semantic,"target_features")){slot=&d->features;bytes=DF192_ROWS*DF192_WIDTH*2;}
        else if(in && !strcmp(semantic,"block_embeddings")){slot=&d->embedding;bytes=16*2048*2;}
        else if(in && !strcmp(semantic,"cos")){slot=&d->cosine;bytes=32*DF192_DIM*2;}
        else if(in && !strcmp(semantic,"sin")){slot=&d->sine;bytes=32*DF192_DIM*2;}
        else if(in && !strcmp(semantic,"start_position")){slot=&d->start;bytes=4;type=OH_NN_INT32;}
        else if(in && !strcmp(semantic,"valid_rows")){slot=&d->valid;bytes=4;type=OH_NN_INT32;}
        else if(in && !strcmp(semantic,"proposal_count")){slot=&d->proposals;bytes=4;type=OH_NN_INT32;}
        else if(!in && !strcmp(semantic,"draft_top1")){slot=&d->top1;bytes=15*4;type=OH_NN_INT32;}
        else if(!in && !strcmp(semantic,"draft_hidden")){slot=&d->hidden;bytes=15*2048*2;}
        REQUIRE(slot && !*slot && bytes==s->bytes && type==s->dtype);*slot=s;
    }
    char extra[2];REQUIRE(fscanf(layout,"%1s",extra)==EOF && !fclose(layout));
}
static uint16_t *angle_table(const char *path) {
    const size_t count=ANGLE_ROWS*DF192_DIM;
    uint16_t *data=malloc(count*2);FILE *f=fopen(path,"rb");
    REQUIRE(data && f && fread(data,2,count,f)==count && !fclose(f));return data;
}
static void set_noise(WindowDraft *d,uint32_t anchor) {
    REQUIRE(anchor<VOCAB && !fseeko(d->embedding_file,(off_t)anchor*4096,SEEK_SET));
    REQUIRE(fread(d->noise,2,2048,d->embedding_file)==2048);
    uint64_t begin=monotonic_ns();put(d->embedding,d->noise,16*4096);d->embedding_write_ns+=monotonic_ns()-begin;
}
static void invoke(WindowDraft *d,const uint16_t *rows,unsigned valid,unsigned count,uint32_t *ids) {
    uint64_t begin=monotonic_ns();
    unsigned drop=d->history+valid>DF192_CAP?d->history+valid-DF192_CAP:0;
    if(drop)for(unsigned i=0;i<12;i++){
        Slot *s=d->past[i];cpu_access(s->fd,DMA_BUF_SYNC_START|DMA_BUF_SYNC_RW);
        window_shift(s->data,d->history,drop);cpu_access(s->fd,DMA_BUF_SYNC_END|DMA_BUF_SYNC_RW);
    }
    uint64_t shifted=monotonic_ns();
    d->history-=drop;unsigned absolute=d->absolute_end;
    REQUIRE(valid<=16 && count<=15 && absolute+valid+16<=ANGLE_ROWS);
    cpu_access(d->features->fd,DMA_BUF_SYNC_START|DMA_BUF_SYNC_WRITE);window_pack(rows,d->features->data,valid);
    cpu_access(d->features->fd,DMA_BUF_SYNC_END|DMA_BUF_SYNC_WRITE);
    for(unsigned i=0;i<2;i++){
        uint16_t table[32*DF192_DIM];memcpy(table,d->angles[i]+absolute*DF192_DIM,16*DF192_DIM*2);
        memcpy(table+16*DF192_DIM,d->angles[i]+(absolute+valid)*DF192_DIM,16*DF192_DIM*2);
        put(i?d->sine:d->cosine,table,sizeof(table));
    }
    put(d->start,&d->history,4);put(d->valid,&valid,4);put(d->proposals,&count,4);
    uint64_t prepared=monotonic_ns();run(&d->graph);uint64_t synced=monotonic_ns();
    if(count){
        cpu_access(d->top1->fd,DMA_BUF_SYNC_START|DMA_BUF_SYNC_READ);const int32_t *pred=d->top1->data;
        for(unsigned i=0;i<count;i++){REQUIRE(pred[i]>=0 && pred[i]<VOCAB);ids[i]=(uint32_t)pred[i];}
        cpu_access(d->top1->fd,DMA_BUF_SYNC_END|DMA_BUF_SYNC_READ);
    }
    for(unsigned i=0;i<12;i++){
        Slot *from=d->present[i],*to=d->past[i];cpu_access(from->fd,DMA_BUF_SYNC_START|DMA_BUF_SYNC_READ);
        cpu_access(to->fd,DMA_BUF_SYNC_START|DMA_BUF_SYNC_WRITE);window_commit(to->data,from->data,d->history,valid);
        cpu_access(to->fd,DMA_BUF_SYNC_END|DMA_BUF_SYNC_WRITE);cpu_access(from->fd,DMA_BUF_SYNC_END|DMA_BUF_SYNC_READ);
    }
    REQUIRE(d->measurements<sizeof(d->timing)/sizeof(d->timing[0]));
    d->timing[d->measurements++]=(HostTiming){count,absolute,valid,shifted-begin,prepared-begin+d->embedding_write_ns,synced-prepared,monotonic_ns()-synced};
    d->embedding_write_ns=0;
    d->history+=valid;d->absolute_end+=valid;if(!count)d->catchups++;
}
WindowDraft *draft_open(const uint16_t *features) {
    WindowDraft *d=calloc(1,sizeof(*d));REQUIRE(d && features);
    d->library=dlopen("/system/lib64/ndk/libhiai_foundation.so",RTLD_NOW|RTLD_LOCAL);REQUIRE(d->library);
    const char *core=getenv("DFLASH_PACKED192_MODEL"),*layout=getenv("DFLASH_PACKED192_LAYOUT"),*embed=getenv("DRAFT_EMBEDDING");
    REQUIRE(core && layout && embed);open_packed(&d->graph,core,getenv("DFLASH_PACKED192_LOAD"),&d->mapping);
    attach_external(&d->graph,d->library,getenv("DFLASH_PACKED192_WEIGHTS"));bind_layout(d,layout);
    d->embedding_file=fopen(embed,"rb");REQUIRE(d->embedding_file);
    d->angles[0]=angle_table("cos.bin");d->angles[1]=angle_table("sin.bin");
    d->noise=calloc(16*2048,2);d->next=malloc(32*DF192_WIDTH*2);d->prompt=malloc(DF192_CAP*DF192_WIDTH*2);
    REQUIRE(d->noise && d->prompt && d->next);d->absolute_end=PROMPT-DF192_CAP;
    memcpy(d->prompt,features+d->absolute_end*DF192_WIDTH,DF192_CAP*DF192_WIDTH*2);
    REQUIRE(!fseeko(d->embedding_file,(off_t)MASK_TOKEN*4096,SEEK_SET));
    REQUIRE(fread(d->noise+2048,2,2048,d->embedding_file)==2048);
    for(unsigned r=2;r<16;r++)memcpy(d->noise+r*2048,d->noise+2048,4096);
    for(unsigned i=0;i<12;i++){
        Slot *s=d->past[i];cpu_access(s->fd,DMA_BUF_SYNC_START|DMA_BUF_SYNC_WRITE);
        memset(s->data,0,s->bytes);cpu_access(s->fd,DMA_BUF_SYNC_END|DMA_BUF_SYNC_WRITE);
    }
    return d;
}
void draft_offer(WindowDraft *d,int position,uint32_t anchor,unsigned count,uint32_t *ids) {
    REQUIRE(d && ids && count>0 && count<=15 && position>=PROMPT);set_noise(d,anchor);
    if(d->prompt){
        for(unsigned offset=0;offset<DF192_CAP-DF192_ROWS;offset+=16)invoke(d,d->prompt+offset*DF192_WIDTH,16,0,NULL);
        memcpy(d->next,d->prompt+(DF192_CAP-DF192_ROWS)*DF192_WIDTH,16*DF192_WIDTH*2);
        free(d->prompt);d->prompt=NULL;d->pending=16;
    }
    REQUIRE(d->pending && d->absolute_end+d->pending==(unsigned)position);
    if(d->pending>16){
        invoke(d,d->next,16,0,NULL);d->pending-=16;
        memmove(d->next,d->next+16*DF192_WIDTH,d->pending*DF192_WIDTH*2);
    }
    invoke(d,d->next,d->pending,count,ids);d->pending=0;
    REQUIRE(d->offers<sizeof(d->frames)/sizeof(d->frames[0]));
    ProposalFrame *frame=&d->frames[d->offers++];frame->position=(unsigned)position;frame->anchor=anchor;frame->count=count;
    memcpy(frame->ids,ids,count*sizeof(uint32_t));d->proposal_slots+=count;
}
void draft_commit(WindowDraft *d,const uint16_t *features,int rows) {
    REQUIRE(d && !d->prompt && features && rows>0 && rows<=16 && d->pending+(unsigned)rows<=32);
    /* The last single-token Target step may skip Propose; preserve its predecessor too. */
    memcpy(d->next+d->pending*DF192_WIDTH,features,(size_t)rows*DF192_WIDTH*2);
    d->pending+=(unsigned)rows;d->commits++;
}
void draft_close(WindowDraft *d) {
    if(!d)return;
    fprintf(stderr,"PACKED192 offers=%u commits=%u cached=%u pending=%u absolute_end=%u proposals=%u catchups=%u\n",d->offers,d->commits,d->history,d->pending,d->absolute_end,d->proposal_slots,d->catchups);
    for(unsigned i=0;i<d->offers;i++) {
        const ProposalFrame *frame=&d->frames[i];
        fprintf(stderr,"PACKED192_OFFER %u %u %u",frame->position,frame->anchor,frame->count);
        for(unsigned j=0;j<frame->count;j++)fprintf(stderr," %u",frame->ids[j]);
        fputc('\n',stderr);
    }
    for(unsigned i=0;i<d->measurements;i++) {
        const HostTiming *t=&d->timing[i];
        fprintf(stderr,"PACKED192_HOST %u %u %u %.3f %.3f %.3f %.3f\n",t->proposals,t->start,t->valid,t->shift/1e6,t->prepare/1e6,t->api/1e6,t->commit/1e6);
    }
    Graph *g=&d->graph;detach_external(g,d->library,getenv("DFLASH_PACKED192_WEIGHTS"));
    close_packed(g,&d->mapping);
    free(d->prompt);free(d->next);free(d->noise);free(d->angles[0]);free(d->angles[1]);
    fclose(d->embedding_file);dlclose(d->library);free(d);
}
