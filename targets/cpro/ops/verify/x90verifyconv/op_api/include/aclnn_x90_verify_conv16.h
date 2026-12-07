
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_X90VERIFY_CONV16_H_
#define ACLNN_X90VERIFY_CONV16_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnX90VerifyConv16GetWorkspaceSize
 * parameters :
 * projected : required
 * history : required
 * filter : required
 * out : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90VerifyConv16GetWorkspaceSize(
    const aclTensor *projected,
    const aclTensor *history,
    const aclTensor *filter,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnX90VerifyConv16
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90VerifyConv16(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
