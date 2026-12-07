
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_TARGET_GDN_GATE_H_
#define ACLNN_TARGET_GDN_GATE_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnTargetGdnGateGetWorkspaceSize
 * parameters :
 * core : required
 * gamma : required
 * gate : required
 * out : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnTargetGdnGateGetWorkspaceSize(
    const aclTensor *core,
    const aclTensor *gamma,
    const aclTensor *gate,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnTargetGdnGate
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnTargetGdnGate(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
