
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_X90WEIGHTED_EXPERT_SUM_H_
#define ACLNN_X90WEIGHTED_EXPERT_SUM_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnX90WeightedExpertSumGetWorkspaceSize
 * parameters :
 * expanded : required
 * mapping : required
 * scales : required
 * out : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90WeightedExpertSumGetWorkspaceSize(
    const aclTensor *expanded,
    const aclTensor *mapping,
    const aclTensor *scales,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnX90WeightedExpertSum
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90WeightedExpertSum(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
