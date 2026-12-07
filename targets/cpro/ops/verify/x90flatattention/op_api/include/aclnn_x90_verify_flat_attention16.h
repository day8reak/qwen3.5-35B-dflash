
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_X90VERIFY_FLAT_ATTENTION16_H_
#define ACLNN_X90VERIFY_FLAT_ATTENTION16_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnX90VerifyFlatAttention16GetWorkspaceSize
 * parameters :
 * query : required
 * key : required
 * value : required
 * mask : required
 * pages : required
 * length : required
 * out : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90VerifyFlatAttention16GetWorkspaceSize(
    const aclTensor *query,
    const aclTensor *key,
    const aclTensor *value,
    const aclTensor *mask,
    const aclTensor *pages,
    const aclTensor *length,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnX90VerifyFlatAttention16
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90VerifyFlatAttention16(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
