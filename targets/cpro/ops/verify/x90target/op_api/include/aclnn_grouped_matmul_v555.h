
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_GROUPED_MATMUL_V555_H_
#define ACLNN_GROUPED_MATMUL_V555_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnGroupedMatmulV555GetWorkspaceSize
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
aclnnStatus aclnnGroupedMatmulV555GetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *weight,
    const aclTensor *scale,
    const aclTensor *groupList,
    const aclTensor *perTokenScale,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnGroupedMatmulV555
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnGroupedMatmulV555(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
