
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_CHUNK_GATED_DELTA_RULE_H_
#define ACLNN_CHUNK_GATED_DELTA_RULE_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnChunkGatedDeltaRuleGetWorkspaceSize
 * parameters :
 * query : required
 * key : required
 * value : required
 * g : required
 * beta : required
 * initialState : required
 * effectiveLength : required
 * chunkSize : required
 * outputFinalState : required
 * useQkL2normInKernel : required
 * coreAttnOut : required
 * lastRecurrentStateOut : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnChunkGatedDeltaRuleGetWorkspaceSize(
    const aclTensor *query,
    const aclTensor *key,
    const aclTensor *value,
    const aclTensor *g,
    const aclTensor *beta,
    const aclTensor *initialState,
    const aclTensor *effectiveLength,
    int64_t chunkSize,
    int64_t outputFinalState,
    int64_t useQkL2normInKernel,
    const aclTensor *coreAttnOut,
    const aclTensor *lastRecurrentStateOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnChunkGatedDeltaRule
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnChunkGatedDeltaRule(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
