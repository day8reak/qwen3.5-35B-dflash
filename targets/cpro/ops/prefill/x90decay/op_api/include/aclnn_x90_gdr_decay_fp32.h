
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_X90GDR_DECAY_FP32_H_
#define ACLNN_X90GDR_DECAY_FP32_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnX90GdrDecayFp32GetWorkspaceSize
 * parameters :
 * a : required
 * dtBias : required
 * negativeExpA : required
 * out : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90GdrDecayFp32GetWorkspaceSize(
    const aclTensor *a,
    const aclTensor *dtBias,
    const aclTensor *negativeExpA,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnX90GdrDecayFp32
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90GdrDecayFp32(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
