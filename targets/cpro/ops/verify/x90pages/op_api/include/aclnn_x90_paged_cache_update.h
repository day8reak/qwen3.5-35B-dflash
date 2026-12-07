
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_X90PAGED_CACHE_UPDATE_H_
#define ACLNN_X90PAGED_CACHE_UPDATE_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnX90PagedCacheUpdateGetWorkspaceSize
 * parameters :
 * x : required
 * updates : required
 * targetBlock : required
 * offsetInBlock : required
 * out : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90PagedCacheUpdateGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *updates,
    const aclTensor *targetBlock,
    const aclTensor *offsetInBlock,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnX90PagedCacheUpdate
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90PagedCacheUpdate(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
