
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_X90CHUNK16PREDICT_RANKS_H_
#define ACLNN_X90CHUNK16PREDICT_RANKS_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnX90Chunk16PredictRanksGetWorkspaceSize
 * parameters :
 * query : required
 * key : required
 * value : required
 * logDecay : required
 * beta : required
 * initial : required
 * count : required
 * coreOut : required
 * ranksOut : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90Chunk16PredictRanksGetWorkspaceSize(
    const aclTensor *query,
    const aclTensor *key,
    const aclTensor *value,
    const aclTensor *logDecay,
    const aclTensor *beta,
    const aclTensor *initial,
    const aclTensor *count,
    const aclTensor *coreOut,
    const aclTensor *ranksOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnX90Chunk16PredictRanks
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90Chunk16PredictRanks(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
