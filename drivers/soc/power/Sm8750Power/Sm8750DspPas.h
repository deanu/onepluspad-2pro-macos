// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include "Sm8750Scm.h"

// Linux qcom_scm_pas_shutdown (qcom_scm.c:1038-1064) requires success
// from both the SMC transport and the PIL service in result[0].
static inline Sm8750ScmStatus sm8750_dsp_shutdown(Sm8750Scm *scm, uint32_t pas, Sm8750SmcResult *out)
{
    const uint64_t args[4] = {pas, 0, 0, 0};
    Sm8750ScmStatus status = Sm8750ScmCall(scm, SM8750_SCM_FID(0, Sm8750ScmSvcPil, 0x06),
                                          SM8750_SCM_ARGS(1, 0, 0, 0, 0), args, out);
    return status == Sm8750ScmOk && (uint32_t)out->x1 ? Sm8750ScmResultError : status;
}
