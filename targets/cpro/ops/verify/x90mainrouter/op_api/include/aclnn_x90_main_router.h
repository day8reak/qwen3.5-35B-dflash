
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_X90MAIN_ROUTER_H_
#define ACLNN_X90MAIN_ROUTER_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnX90MainRouterGetWorkspaceSize
 * parameters :
 * x : required
 * yOut : required
 * idsOut : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90MainRouterGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *yOut,
    const aclTensor *idsOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnX90MainRouter
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90MainRouter(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
