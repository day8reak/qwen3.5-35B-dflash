
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_X90VERIFY_ROUTED_TOP8_H_
#define ACLNN_X90VERIFY_ROUTED_TOP8_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnX90VerifyRoutedTop8GetWorkspaceSize
 * parameters :
 * x : required
 * weight : required
 * scale : required
 * expertIds : required
 * perTokenScale : required
 * out : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90VerifyRoutedTop8GetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *weight,
    const aclTensor *scale,
    const aclTensor *expertIds,
    const aclTensor *perTokenScale,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnX90VerifyRoutedTop8
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90VerifyRoutedTop8(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
