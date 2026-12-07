
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_X90CONCAT_PAIR_H_
#define ACLNN_X90CONCAT_PAIR_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnX90ConcatPairGetWorkspaceSize
 * parameters :
 * left : required
 * right : required
 * axis : required
 * out : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90ConcatPairGetWorkspaceSize(
    const aclTensor *left,
    const aclTensor *right,
    int64_t axis,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnX90ConcatPair
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90ConcatPair(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
