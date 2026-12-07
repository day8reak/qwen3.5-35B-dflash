
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_CONV_STATE_WINDOW_H_
#define ACLNN_CONV_STATE_WINDOW_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnConvStateWindowGetWorkspaceSize
 * parameters :
 * joined : required
 * effectiveLength : required
 * out : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnConvStateWindowGetWorkspaceSize(
    const aclTensor *joined,
    const aclTensor *effectiveLength,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnConvStateWindow
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnConvStateWindow(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
