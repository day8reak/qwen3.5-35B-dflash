
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_TARGET_EXPERT_SWIGLU_H_
#define ACLNN_TARGET_EXPERT_SWIGLU_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnTargetExpertSwigluGetWorkspaceSize
 * parameters :
 * gateUp : required
 * out : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnTargetExpertSwigluGetWorkspaceSize(
    const aclTensor *gateUp,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnTargetExpertSwiglu
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnTargetExpertSwiglu(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
