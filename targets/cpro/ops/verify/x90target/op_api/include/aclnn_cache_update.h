
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_CACHE_UPDATE_H_
#define ACLNN_CACHE_UPDATE_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnCacheUpdateGetWorkspaceSize
 * parameters :
 * xRef : required
 * updates : required
 * targetBlock : required
 * offsetInBlock : required
 * xRef : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnCacheUpdateGetWorkspaceSize(
    aclTensor *xRef,
    const aclTensor *updates,
    const aclTensor *targetBlock,
    const aclTensor *offsetInBlock,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnCacheUpdate
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnCacheUpdate(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
