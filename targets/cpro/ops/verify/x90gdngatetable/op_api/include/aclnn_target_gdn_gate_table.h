
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_TARGET_GDN_GATE_TABLE_H_
#define ACLNN_TARGET_GDN_GATE_TABLE_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnTargetGdnGateTableGetWorkspaceSize
 * parameters :
 * core : required
 * gamma : required
 * gate : required
 * siluTable : required
 * out : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnTargetGdnGateTableGetWorkspaceSize(
    const aclTensor *core,
    const aclTensor *gamma,
    const aclTensor *gate,
    const aclTensor *siluTable,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnTargetGdnGateTable
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnTargetGdnGateTable(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
