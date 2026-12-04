// The locked vendor generator requires an OpType-derived source basename for
// every kernel entry.  Keep one implementation body so the qualified S8xS4
// layout, pipeline events, and FP16 partial accumulation cannot drift.
#include "qwen35_w4_a8_projection_impl.h"
