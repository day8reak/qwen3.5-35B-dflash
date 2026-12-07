
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_RMSNORM_PATCH_H_
#define ACLNN_RMSNORM_PATCH_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnRmsnormPatchGetWorkspaceSize
 * parameters :
 * x : required
 * gamma : required
 * out : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnRmsnormPatchGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *gamma,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnRmsnormPatch
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnRmsnormPatch(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
