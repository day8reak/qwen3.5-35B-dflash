
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_REDUCE_SUM_CPRO_H_
#define ACLNN_REDUCE_SUM_CPRO_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnReduceSumCproGetWorkspaceSize
 * parameters :
 * x : required
 * axes : required
 * keepDims : required
 * out : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnReduceSumCproGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *axes,
    int64_t keepDims,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnReduceSumCpro
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnReduceSumCpro(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
