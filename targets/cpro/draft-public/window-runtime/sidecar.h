#pragma once
#include <dlfcn.h>
static void attach_external(Graph *g,void *library,const char *weights) {
    if(!weights || !*weights)return;
    OH_NN_ReturnCode (*attach)(OH_NNExecutor *,const char *)=dlsym(library,"HMS_HiAIExecutor_InitWeights");
    REQUIRE(attach);CHECK(attach(g->exec,weights));
}
static void detach_external(Graph *g,void *library,const char *weights) {
    if(!weights || !*weights)return;
    OH_NN_ReturnCode (*detach)(OH_NNExecutor *)=dlsym(library,"HMS_HiAIExecutor_DeinitWeights");
    REQUIRE(detach);CHECK(detach(g->exec));
}
