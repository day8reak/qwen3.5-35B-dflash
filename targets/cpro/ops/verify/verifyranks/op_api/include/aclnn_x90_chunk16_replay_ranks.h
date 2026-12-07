
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_X90CHUNK16REPLAY_RANKS_H_
#define ACLNN_X90CHUNK16REPLAY_RANKS_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnX90Chunk16ReplayRanksGetWorkspaceSize
 * parameters :
 * key : required
 * value : required
 * logDecay : required
 * beta : required
 * initial : required
 * count : required
 * ranks : required
 * out : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90Chunk16ReplayRanksGetWorkspaceSize(
    const aclTensor *key,
    const aclTensor *value,
    const aclTensor *logDecay,
    const aclTensor *beta,
    const aclTensor *initial,
    const aclTensor *count,
    const aclTensor *ranks,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnX90Chunk16ReplayRanks
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90Chunk16ReplayRanks(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
