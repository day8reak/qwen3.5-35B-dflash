
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_X90DECODE_QLINEAR_EXTRA_H_
#define ACLNN_X90DECODE_QLINEAR_EXTRA_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnX90DecodeQLinearExtraGetWorkspaceSize
 * parameters :
 * x1 : required
 * x2 : required
 * scale : required
 * pertokenScale : required
 * out : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90DecodeQLinearExtraGetWorkspaceSize(
    const aclTensor *x1,
    const aclTensor *x2,
    const aclTensor *scale,
    const aclTensor *pertokenScale,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnX90DecodeQLinearExtra
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90DecodeQLinearExtra(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
