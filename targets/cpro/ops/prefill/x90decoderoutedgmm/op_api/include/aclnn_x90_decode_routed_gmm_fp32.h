
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_X90DECODE_ROUTED_GMM_FP32_H_
#define ACLNN_X90DECODE_ROUTED_GMM_FP32_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnX90DecodeRoutedGmmFp32GetWorkspaceSize
 * parameters :
 * x : required
 * weight : required
 * scale : required
 * groupList : required
 * perTokenScale : required
 * out : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90DecodeRoutedGmmFp32GetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *weight,
    const aclTensor *scale,
    const aclTensor *groupList,
    const aclTensor *perTokenScale,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnX90DecodeRoutedGmmFp32
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90DecodeRoutedGmmFp32(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
