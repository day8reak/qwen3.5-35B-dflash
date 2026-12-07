
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_X90VERIFY_ACCEPT16_H_
#define ACLNN_X90VERIFY_ACCEPT16_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnX90VerifyAccept16GetWorkspaceSize
 * parameters :
 * targetIds : required
 * inputIds : required
 * valid : required
 * acceptedOut : required
 * followingOut : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90VerifyAccept16GetWorkspaceSize(
    const aclTensor *targetIds,
    const aclTensor *inputIds,
    const aclTensor *valid,
    const aclTensor *acceptedOut,
    const aclTensor *followingOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnX90VerifyAccept16
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90VerifyAccept16(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
