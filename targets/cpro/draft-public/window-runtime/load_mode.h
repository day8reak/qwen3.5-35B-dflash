#pragma once
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
typedef struct {void *data;size_t bytes;} DraftMapping;
static void open_packed(Graph *graph,const char *model,const char *mode,DraftMapping *map) {
    REQUIRE(mode && (!strcmp(mode,"buffer") || !strcmp(mode,"file")));
    if(!strcmp(mode,"buffer")) {
        int fd=open(model,O_RDONLY);struct stat st;
        REQUIRE(fd>=0 && !fstat(fd,&st) && st.st_size>0);
        map->bytes=(size_t)st.st_size;map->data=mmap(NULL,map->bytes,PROT_READ,MAP_PRIVATE,fd,0);
        REQUIRE(map->data!=MAP_FAILED && !close(fd));
    }
    fprintf(stderr,"PACKED_EXECUTOR_BEGIN %s\n",mode);
    load_graph_source(graph,model,map->data,map->bytes);
    fprintf(stderr,"PACKED_EXECUTOR_CONSTRUCTED %s\n",mode);
}
static void close_packed(Graph *g,DraftMapping *mapping) {
    for(size_t i=0;i<g->inputs+g->outputs;i++){
        OH_NNTensor_Destroy(&g->slots[i].tensor);OH_NNTensorDesc_Destroy(&g->slots[i].desc);
    }
    free(g->slots);OH_NNExecutor_Destroy(&g->exec);OH_NNCompilation_Destroy(&g->comp);
    if(mapping->data)REQUIRE(!munmap(mapping->data,mapping->bytes));
}
