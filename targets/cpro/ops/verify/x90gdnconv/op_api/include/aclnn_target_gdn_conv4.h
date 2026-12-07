
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_TARGET_GDN_CONV4_H_
#define ACLNN_TARGET_GDN_CONV4_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnTargetGdnConv4GetWorkspaceSize
 * parameters :
 * x : required
 * filter : required
 * out : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnTargetGdnConv4GetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *filter,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnTargetGdnConv4
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnTargetGdnConv4(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
