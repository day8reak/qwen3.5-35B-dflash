
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_X90OFFSET_RMSNORM_H_
#define ACLNN_X90OFFSET_RMSNORM_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnX90OffsetRmsnormGetWorkspaceSize
 * parameters :
 * x : required
 * gamma : required
 * out : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90OffsetRmsnormGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *gamma,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnX90OffsetRmsnorm
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90OffsetRmsnorm(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
