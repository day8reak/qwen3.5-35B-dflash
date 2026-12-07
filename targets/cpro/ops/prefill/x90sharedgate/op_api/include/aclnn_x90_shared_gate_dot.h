
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_X90SHARED_GATE_DOT_H_
#define ACLNN_X90SHARED_GATE_DOT_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnX90SharedGateDotGetWorkspaceSize
 * parameters :
 * x : required
 * w : required
 * out : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90SharedGateDotGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *w,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnX90SharedGateDot
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90SharedGateDot(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
