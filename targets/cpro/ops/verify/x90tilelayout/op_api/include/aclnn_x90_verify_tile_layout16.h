
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_X90VERIFY_TILE_LAYOUT16_H_
#define ACLNN_X90VERIFY_TILE_LAYOUT16_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnX90VerifyTileLayout16GetWorkspaceSize
 * parameters :
 * input : required
 * out : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90VerifyTileLayout16GetWorkspaceSize(
    const aclTensor *input,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnX90VerifyTileLayout16
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnX90VerifyTileLayout16(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
