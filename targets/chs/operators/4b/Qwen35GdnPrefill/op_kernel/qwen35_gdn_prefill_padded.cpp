// Keep the exact recurrence implementation shared with Qwen35GdnPrefill.
// The packaged header also defines qwen35_gdn_prefill_padded, whose additional
// FP16 carrier supplies the runtime logical row count.
#include "qwen35_gdn_prefill_impl.h"
