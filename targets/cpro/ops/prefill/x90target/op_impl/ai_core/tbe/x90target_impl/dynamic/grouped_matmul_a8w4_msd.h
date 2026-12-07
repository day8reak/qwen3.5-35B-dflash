/*!
 * \file grouped_matmul_a8w4_msd.h
 * \brief Production A8W4 MSD GroupedMatmul kernel for Ascend 310B4.
 *
 * Fixed broad-shape-safe path:
 * - exact int8 three-plane identity high=x>>4, low=7-(x&15);
 * - full-row Q2/Q3/Q8 H/L production with both planes resident in L0A;
 * - four direct packed-I4ZN GM-to-B2 K64 passes for each N1024 batch,
 *   retaining two K128 passes for an N512 residual;
 * - -7*sum(W) folded into the low L0C component with one packed -7 MMAD;
 * - legacy PairReduceSum scale compaction with FP16 V-pipe consumption; and
 * - valid-row scalar-DEQ Fixpipe over M16-pitched L0C plus FP16 Q-channel
 *   MulAddDst accumulation.
 *
 * Q8 isolated validation: 99.9999847% cosine similarity. Q2/Q3 plus the
 * balanced direct-B2 exit are validated by full-model inference.
 *
 * The production layout uses an exact-fit 122,880-byte UB lifetime model:
 * the dead mask allocation is removed, the FP16 destination is sized by its
 * real type, the raw Fixpipe tile aliases the accumulator workspace, and the
 * final per-token scale is read directly from GM.
 *
 * Optional layout experiments:
 * - GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL stores each physical activation row
 *   as [H Q0..Q7 | L Q0..Q7] in one UB/L1 allocation while retaining two
 *   proven 32-block MTE3 publications.
 * - GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL_ONE_MTE1 loads that combined image
 *   into resident L0A with one 64-fractal MTE1 command.
 * - GMM_WEIGHT_DIRECT_B2_K128_CROSS_CHANNEL_LOOKAHEAD uses the current
 *   channel's second K128 Cube interval to fill ping with the next logical
 *   channel's first K128 weight pass.
 * - GMM_WEIGHT_DIRECT_B2_K128_CROSS_CHANNEL_POST_CUBE_ISSUE is the same
 *   lookahead, but queues the current pass-1 MMADs before issuing the
 *   successor transfer.
 * - GMM_WEIGHT_DIRECT_B2_K128_SINGLE_LOAD_PROBE emits one direct B2 load for
 *   a K128 pass only when its N range spans the complete physical-N image.
 *   A partial I4ZN N batch has a hole between its two K64 source spans, so it
 *   deliberately retains the proven two-load path.
 *
 * Optional profiling imported from the experimental 310B branch:
 * - GMM_STAGE_PROFILE
 * - GMM_STAGE_PROFILE_EDGE_DETAIL (requires GMM_STAGE_PROFILE)
 * - GMM_STAGE_PROFILE_FIXPIPE_BY_M (requires edge detail)
 * - GMM_STAGE_PROFILE_FIXPIPE_RELAY_SPLIT (requires Fixpipe-by-M)
 * - GMM_STAGE_PROFILE_FIXPIPE_ACQUIRE_SPLIT (requires relay split)
 * - GMM_STAGE_TRACE_ONE_TILE (standalone diagnostic timeline)
 *
 * Numerical scheduling probes (valid output is required):
 * - GMM_EARLY_HIGH_FIXPIPE_OVERLAP publishes the final high MMAD before
 *   queuing the final low/correction MMADs, allowing high Fixpipe execution
 *   to overlap those two M-pipe commands.
 * - GMM_SCALE_COMPACT_EARLY_FP16 casts compact scales while their packed
 *   ping/pong producer slots are dead, moving the Cast off the post-Fixpipe
 *   consumer boundary without adding UB.
 * - GMM_CROSS_TILE_X_PREFETCH copies the successor tile's X image into the
 *   released raw/Phase-X arena while MTE3 drains the current tile directly
 *   from the persistent FP16 accumulator. It is the first, independently
 *   testable stage of the cross-tile software pipeline.
 * - GMM_CROSS_TILE_B2_Q0_PRELOAD (requires the X-prefetch stage) additionally
 *   fills successor q0's first two physical B2 passes before the current
 *   output drain. The remaining q0 passes retain the production ping/pong
 *   pipeline.
 * - GMM_CROSS_TILE_SCALE_Q01_PRELOAD (requires the X-prefetch stage)
 *   additionally fills successor cb0/q0 and q1 packed-scale slots. The
 *   successor consumes the ordinary MTE2_V edges and then resumes the
 *   production pair scheduler.
 *
 * Standalone floor markers (invalid numerical output, marker 366):
 * - GMM_FLOOR_WEIGHT_DIRECT_B2: exact production weight bytes/commands;
 * - GMM_FLOOR_WEIGHT_DIRECT_B2_MIN_PAYLOAD: identical command sites with
 *   one legal 512-byte B2 fractal per LoadData command;
 * - GMM_FLOOR_WEIGHT_DIRECT_B2_K128_CONTIG: exact production weight bytes
 *   with one contiguous LoadData command per K128 pass (hypothetical
 *   K128-major packed-weight layout, mode 8);
 * - GMM_FLOOR_TOTAL_GM: compulsory weights, X, scales, token scales, output;
 * - GMM_FLOOR_TOTAL_GM_K128_CONTIG: identical total-GM traffic with the
 *   hypothetical one-command K128-contiguous weight stream (mode 9);
 * - GMM_FLOOR_WEIGHT_L1_K256_STAGED: existing packed weights through one
 *   strided GM-to-L1 plus one compact L1-to-L0B command per channel (mode 10);
 * - GMM_FLOOR_WEIGHT_CUBE_K128_PIPELINE: exact existing-layout direct-B2
 *   transfers feeding the legacy four-MMAD-per-pass Cube control stream
 *   (mode 11);
 * - GMM_FLOOR_TOTAL_GM_CUBE_K128_PIPELINE: mode 11 plus compulsory X,
 *   scale, per-token-scale and output traffic (mode 12; secondary fields
 *   report this non-weight GM traffic and work_units reports Cube work);
 * - GMM_FLOOR_TOTAL_GM_CUBE_K128_CONTIG_PIPELINE: the same composite
 *   weight/Cube/GM floor using the hypothetical one-command-per-pass
 *   K128-major packed-weight stream (mode 13, same counter roles as mode 12);
 * - GMM_FLOOR_TOTAL_GM_WEIGHT_L1_K256_CUBE_PIPELINE: existing-layout
 *   one-command K256 GM-to-L1 staging, one L1-to-L0B publication, two K128
 *   Cube passes and all compulsory non-weight GM traffic (mode 14);
 * - GMM_FLOOR_TOTAL_GM_WEIGHT_L1_K256_K128_B2_CUBE_PIPELINE: mode 14 with
 *   two K128 L1-to-L0B publications into ping/pong B2 banks, allowing MTE1
 *   and Cube to overlap while retaining one GM-to-L1 command per channel
 *   and the existing packed-weight layout (mode 15);
 * - GMM_FLOOR_TOTAL_GM_PHASEX_CUBE_K128_PIPELINE: mode 12 plus the real
 *   Phase-X decomposition, padded H/L publication and resident H/L/ones
 *   L0A image (mode 16; the numerical epilogue remains synthetic);
 * - GMM_FLOOR_FULL_CURRENT_LAYOUT_PIPELINE: time the validated production
 *   schedule itself, including Phase X, scale compaction, Fixpipe/vector
 *   epilogue and output copy (mode 17; the report overwrites output[0..43]);
 * - GMM_FLOOR_FULL_CURRENT_LAYOUT_PHASEX_B2_PASS0_LOOKAHEAD: mode 17 with
 *   only cb0/q0's first physical weight pass issued after the X read and
 *   before Phase-X vector work (mode 18; counters remain identical);
 * - GMM_FLOOR_TOTAL_GM_CUBE_RADIX7_PIPELINE: mode 12 with the radix-7
 *   three-MMAD Cube stream (mode 19; numerical output is invalid);
 * - GMM_FLOOR_WEIGHT_DIRECT_B2_K64_N1024: actual-I4ZN K64/N1024 direct-B2
 *   traffic with the existing K128/N512 path for an N512 remainder
 *   (mode 20);
 * - GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_ADAPTIVE_PIPELINE: mode 20 feeding
 *   the matching K64/N1024 plus residual K128/N512 Cube stream together
 *   with all compulsory non-weight GM traffic (mode 21);
 * - GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_RADIX7_PIPELINE: mode 21 geometry
 *   with the promoted three-MMAD radix-7 Cube stream (mode 22);
 * - GMM_FLOOR_TOTAL_GM_PHASEX_CUBE_K64_N1024_RADIX7_PIPELINE: mode 22 plus
 *   real Phase-X decomposition, H/L publication and resident H/L/ones L0A
 *   image (mode 23; the numerical epilogue remains synthetic);
 * - GMM_FLOOR_WEIGHT_DIRECT_B2_K64_N1024_MIN_PAYLOAD: current production
 *   K64/N1024 plus residual K128/N512 command sites with one legal 512-byte
 *   fractal per command (mode 24);
 * - GMM_FLOOR_WEIGHT_DIRECT_B2_K64_N768: two actual-I4ZN K64/N768 batches
 *   for N1536, retaining the exact 201,326,592-byte weight stream (mode 25);
 * - GMM_FLOOR_TOTAL_GM_CUBE_K64_N768_RADIX7_PIPELINE: mode 25 plus all
 *   compulsory non-weight GM traffic and radix-7 Cube work (mode 26);
 * - GMM_FLOOR_TOTAL_GM_CUBE_M32_STACKED_K64_N1024_RADIX7_PIPELINE: current
 *   external-GM geometry with two M32 MMADs per pass, modelling stacked
 *   [H;L] and [0;-7] A images (mode 27; invalid numerical output);
 * - GMM_FLOOR_TOTAL_GM_CUBE_K128_N1024_SINGLE_B2_RADIX7_PIPELINE: two
 *   serial full-B2 K128 passes for a physical-N1024 tensor (mode 28). It
 *   rejects N1536/N2048 because their selected N1024 spans are not
 *   contiguous in actual I4ZN GM layout;
 * - GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_RADIX7_MIN_PAYLOAD_PIPELINE: mode 22
 *   with every weight command reduced to one legal 512-byte B2 fractal,
 *   retaining all non-weight GM and radix-7 Cube work (mode 29);
 * - GMM_FLOOR_CUBE_K128: legacy four-MMAD K128 arithmetic control stream;
 * - GMM_FLOOR_PHASEX: X read, three-plane pack, L1 publish, resident L0A;
 * - GMM_FLOOR_EPILOGUE: scalar Fixpipe, FP16 accumulation, output; and
 * - GMM_FLOOR_EMPTY: launch/dispatch and report-writing baseline.
 */
 #ifndef ASCENDC_GROUPED_MATMUL_A8W4_MSD_H
 #define ASCENDC_GROUPED_MATMUL_A8W4_MSD_H
//  #define GMM_FLOOR_WEIGHT_DIRECT_B2_K64_N1024 1
//  #define GMM_FLOOR_WEIGHT_DIRECT_B2_K64_N1024_MIN_PAYLOAD 1
//  #define GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_RADIX7_PIPELINE 1
//  #define GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_RADIX7_MIN_PAYLOAD_PIPELINE 1
//  #define GMM_FLOOR_WEIGHT_DIRECT_B2_K64_N768 1
//  #define GMM_FLOOR_TOTAL_GM_CUBE_K64_N768_RADIX7_PIPELINE 1
//  #define GMM_FLOOR_TOTAL_GM_CUBE_M32_STACKED_K64_N1024_RADIX7_PIPELINE 1
//  #define GMM_FLOOR_TOTAL_GM_CUBE_K128_N1024_SINGLE_B2_RADIX7_PIPELINE 1
//  #define GMM_EARLY_HIGH_FIXPIPE_OVERLAP 1
//  #define GMM_SCALE_COMPACT_EARLY_FP16 1
 #define GMM_CROSS_TILE_X_PREFETCH 1
//  #define GMM_CROSS_TILE_B2_Q0_PRELOAD 1
 #define GMM_CROSS_TILE_SCALE_Q01_PRELOAD 1
//  #define GMM_FLOOR_FULL_CURRENT_LAYOUT_PIPELINE 1
//  #define GMM_FLOOR_FULL_CURRENT_LAYOUT_PIPELINE 1
 // #define GMM_FLOOR_TOTAL_GM_CUBE_K128_PIPELINE 1
 // #define GMM_FLOOR_TOTAL_GM_CUBE_K128_CONTIG_PIPELINE 1
 // #define GMM_FLOOR_TOTAL_GM_PHASEX_CUBE_K128_PIPELINE 1
//  #define GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_RADIX7_PIPELINE 1
//  #define GMM_FLOOR_TOTAL_GM_PHASEX_CUBE_K64_N1024_RADIX7_PIPELINE 1
//  #define GMM_STAGE_PROFILE 1
//  #define GMM_STAGE_PROFILE_EDGE_DETAIL 1
 // #define GMM_FLOOR_FULL_CURRENT_LAYOUT_PHASEX_B2_PASS0_LOOKAHEAD 1
#include "grouped_matmul_utils.h"
#include "kernel_operator.h"

// Standalone lower-bound binaries.  Define exactly one floor at a time.
// They deliberately do not produce a valid matmul result; y[0...] contains
// marker 366 followed by base-2048 encoded counters.
#if (defined(GMM_FLOOR_WEIGHT_DIRECT_B2) + \
     defined(GMM_FLOOR_WEIGHT_DIRECT_B2_MIN_PAYLOAD) + \
     defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K128_CONTIG) + \
     defined(GMM_FLOOR_TOTAL_GM) + \
     defined(GMM_FLOOR_TOTAL_GM_K128_CONTIG) + \
     defined(GMM_FLOOR_WEIGHT_L1_K256_STAGED) + \
     defined(GMM_FLOOR_WEIGHT_CUBE_K128_PIPELINE) + \
     defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_PIPELINE) + \
     defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_CONTIG_PIPELINE) + \
     defined(GMM_FLOOR_TOTAL_GM_WEIGHT_L1_K256_CUBE_PIPELINE) + \
     defined(GMM_FLOOR_TOTAL_GM_WEIGHT_L1_K256_K128_B2_CUBE_PIPELINE) + \
     defined(GMM_FLOOR_TOTAL_GM_PHASEX_CUBE_K128_PIPELINE) + \
     defined(GMM_FLOOR_FULL_CURRENT_LAYOUT_PIPELINE) + \
     defined(GMM_FLOOR_FULL_CURRENT_LAYOUT_PHASEX_B2_PASS0_LOOKAHEAD) + \
     defined(GMM_FLOOR_TOTAL_GM_CUBE_RADIX7_PIPELINE) + \
     defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K64_N1024) + \
     defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_ADAPTIVE_PIPELINE) + \
     defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_RADIX7_PIPELINE) + \
     defined(GMM_FLOOR_TOTAL_GM_PHASEX_CUBE_K64_N1024_RADIX7_PIPELINE) + \
     defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K64_N1024_MIN_PAYLOAD) + \
     defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K64_N768) + \
     defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N768_RADIX7_PIPELINE) + \
     defined(GMM_FLOOR_TOTAL_GM_CUBE_M32_STACKED_K64_N1024_RADIX7_PIPELINE) + \
     defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_N1024_SINGLE_B2_RADIX7_PIPELINE) + \
     defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_RADIX7_MIN_PAYLOAD_PIPELINE) + \
     defined(GMM_FLOOR_CUBE_K128) + \
     defined(GMM_FLOOR_PHASEX) + \
     defined(GMM_FLOOR_EPILOGUE) + \
     defined(GMM_FLOOR_EMPTY)) > 1
#error "Define exactly one GMM_FLOOR_* mode"
#endif

#if defined(GMM_FLOOR_WEIGHT_DIRECT_B2) || \
    defined(GMM_FLOOR_WEIGHT_DIRECT_B2_MIN_PAYLOAD) || \
    defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K128_CONTIG) || \
    defined(GMM_FLOOR_TOTAL_GM) || \
    defined(GMM_FLOOR_TOTAL_GM_K128_CONTIG) || \
    defined(GMM_FLOOR_WEIGHT_L1_K256_STAGED) || \
    defined(GMM_FLOOR_WEIGHT_CUBE_K128_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_CONTIG_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_WEIGHT_L1_K256_CUBE_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_WEIGHT_L1_K256_K128_B2_CUBE_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_PHASEX_CUBE_K128_PIPELINE) || \
    defined(GMM_FLOOR_FULL_CURRENT_LAYOUT_PIPELINE) || \
    defined(GMM_FLOOR_FULL_CURRENT_LAYOUT_PHASEX_B2_PASS0_LOOKAHEAD) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_RADIX7_PIPELINE) || \
    defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K64_N1024) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_ADAPTIVE_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_RADIX7_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_PHASEX_CUBE_K64_N1024_RADIX7_PIPELINE) || \
    defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K64_N1024_MIN_PAYLOAD) || \
    defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K64_N768) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N768_RADIX7_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_M32_STACKED_K64_N1024_RADIX7_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_N1024_SINGLE_B2_RADIX7_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_RADIX7_MIN_PAYLOAD_PIPELINE) || \
    defined(GMM_FLOOR_CUBE_K128) || \
    defined(GMM_FLOOR_PHASEX) || \
    defined(GMM_FLOOR_EPILOGUE) || \
    defined(GMM_FLOOR_EMPTY)
#define GMM_FLOOR_MODE_ACTIVE
#endif

#if defined(GMM_FLOOR_WEIGHT_L1_K256_STAGED) || \
    defined(GMM_FLOOR_TOTAL_GM_WEIGHT_L1_K256_CUBE_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_WEIGHT_L1_K256_K128_B2_CUBE_PIPELINE)
#define GMM_NEEDS_WEIGHT_L1_FLOOR
#endif

// Shared traits for the composite-floor ladder.  Modes 21-23 have identical
// K64/N1024 plus residual K128/N512 traffic geometry.  Modes 16 and 23 add
// the real Phase-X producer; modes 19, 22 and 23 use radix-7 arithmetic.
#if defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_ADAPTIVE_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_RADIX7_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_PHASEX_CUBE_K64_N1024_RADIX7_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_M32_STACKED_K64_N1024_RADIX7_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_RADIX7_MIN_PAYLOAD_PIPELINE)
#define GMM_FLOOR_K64_N1024_COMPOSITE
#endif

#if defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N768_RADIX7_PIPELINE)
#define GMM_FLOOR_K64_N768_COMPOSITE
#endif

#if defined(GMM_FLOOR_K64_N1024_COMPOSITE) || \
    defined(GMM_FLOOR_K64_N768_COMPOSITE)
#define GMM_FLOOR_WIDE_K64_COMPOSITE
#endif

#if defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_N1024_SINGLE_B2_RADIX7_PIPELINE)
#define GMM_FLOOR_SINGLE_B2_K128_COMPOSITE
#endif

#if defined(GMM_FLOOR_TOTAL_GM_PHASEX_CUBE_K128_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_PHASEX_CUBE_K64_N1024_RADIX7_PIPELINE)
#define GMM_FLOOR_REAL_PHASEX_COMPOSITE
#endif

#if defined(GMM_FLOOR_TOTAL_GM_CUBE_RADIX7_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_RADIX7_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_PHASEX_CUBE_K64_N1024_RADIX7_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N768_RADIX7_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_M32_STACKED_K64_N1024_RADIX7_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_N1024_SINGLE_B2_RADIX7_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_RADIX7_MIN_PAYLOAD_PIPELINE)
#define GMM_FLOOR_RADIX7_COMPOSITE
#endif

#if defined(GMM_WEIGHT_DIRECT_B2_K128_CROSS_CHANNEL_LOOKAHEAD) || \
    defined(GMM_WEIGHT_DIRECT_B2_K128_CROSS_CHANNEL_POST_CUBE_ISSUE)
#error "The production K64/N1024 path has its own four-pass B2 ownership schedule; K128 cross-channel lookahead is unsupported"
#endif

#if defined(GMM_FLOOR_MODE_ACTIVE) && \
    (defined(GMM_STAGE_PROFILE) || \
     defined(GMM_STAGE_TRACE_ONE_TILE))
#error "GMM_FLOOR_* modes are standalone and cannot use stage profile/trace"
#endif

#if defined(GMM_EARLY_HIGH_FIXPIPE_OVERLAP) && \
    defined(GMM_FLOOR_MODE_ACTIVE)
#error "GMM_EARLY_HIGH_FIXPIPE_OVERLAP is a numerical production probe"
#endif

#if defined(GMM_SCALE_COMPACT_EARLY_FP16) && \
    defined(GMM_FLOOR_MODE_ACTIVE)
#error "GMM_SCALE_COMPACT_EARLY_FP16 is a numerical production probe"
#endif

#if defined(GMM_CROSS_TILE_X_PREFETCH) && \
    defined(GMM_FLOOR_MODE_ACTIVE)
#error "GMM_CROSS_TILE_X_PREFETCH is a numerical production probe"
#endif

#if defined(GMM_CROSS_TILE_B2_Q0_PRELOAD) && \
    !defined(GMM_CROSS_TILE_X_PREFETCH)
#error "GMM_CROSS_TILE_B2_Q0_PRELOAD requires GMM_CROSS_TILE_X_PREFETCH"
#endif

#if defined(GMM_CROSS_TILE_SCALE_Q01_PRELOAD) && \
    !defined(GMM_CROSS_TILE_X_PREFETCH)
#error "GMM_CROSS_TILE_SCALE_Q01_PRELOAD requires GMM_CROSS_TILE_X_PREFETCH"
#endif

#if defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL_ONE_MTE1) && \
    !defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL)
#error "GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL_ONE_MTE1 requires GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL"
#endif

#if defined(GMM_WEIGHT_DIRECT_B2_K128_CROSS_CHANNEL_LOOKAHEAD) && \
    defined(GMM_WEIGHT_DIRECT_B2_K128_CROSS_CHANNEL_POST_CUBE_ISSUE)
#error "GMM direct-B2 cross-channel lookahead variants are mutually exclusive"
#endif

#if defined(GMM_FLOOR_FULL_CURRENT_LAYOUT_PHASEX_B2_PASS0_LOOKAHEAD) && \
    (defined(GMM_WEIGHT_DIRECT_B2_K128_CROSS_CHANNEL_LOOKAHEAD) || \
     defined(GMM_WEIGHT_DIRECT_B2_K128_CROSS_CHANNEL_POST_CUBE_ISSUE))
#error "Mode 18 cannot be combined with cross-channel weight lookahead"
#endif

#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL) && \
    !defined(GMM_STAGE_PROFILE)
#error "GMM_STAGE_PROFILE_EDGE_DETAIL requires GMM_STAGE_PROFILE"
#endif

#if defined(GMM_STAGE_PROFILE_FIXPIPE_BY_M) && \
    (!defined(GMM_STAGE_PROFILE) || \
     !defined(GMM_STAGE_PROFILE_EDGE_DETAIL))
#error "GMM_STAGE_PROFILE_FIXPIPE_BY_M requires stage and edge-detail profiling"
#endif

#if defined(GMM_STAGE_PROFILE_FIXPIPE_RELAY_SPLIT) && \
    !defined(GMM_STAGE_PROFILE_FIXPIPE_BY_M)
#error "GMM_STAGE_PROFILE_FIXPIPE_RELAY_SPLIT requires GMM_STAGE_PROFILE_FIXPIPE_BY_M"
#endif

#if defined(GMM_STAGE_PROFILE_FIXPIPE_ACQUIRE_SPLIT) && \
    !defined(GMM_STAGE_PROFILE_FIXPIPE_RELAY_SPLIT)
#error "GMM_STAGE_PROFILE_FIXPIPE_ACQUIRE_SPLIT requires GMM_STAGE_PROFILE_FIXPIPE_RELAY_SPLIT"
#endif

#if defined(GMM_STAGE_TRACE_ONE_TILE) && defined(GMM_STAGE_PROFILE)
#error "GMM_STAGE_TRACE_ONE_TILE and GMM_STAGE_PROFILE are mutually exclusive"
#endif

#if defined(GMM_STAGE_TRACE_FIRST_ACTIVE) && \
    !defined(GMM_STAGE_TRACE_ONE_TILE)
#error "GMM_STAGE_TRACE_FIRST_ACTIVE requires GMM_STAGE_TRACE_ONE_TILE"
#endif

#if defined(GMM_STAGE_TRACE_ACTIVE_ORDINAL) && \
    !defined(GMM_STAGE_TRACE_FIRST_ACTIVE)
#error "GMM_STAGE_TRACE_ACTIVE_ORDINAL requires GMM_STAGE_TRACE_FIRST_ACTIVE"
#endif

#ifndef GMM_STAGE_TRACE_GROUP
#define GMM_STAGE_TRACE_GROUP 0
#endif

#ifndef GMM_STAGE_TRACE_ITER
#define GMM_STAGE_TRACE_ITER 0
#endif

#if defined(GMM_STAGE_TRACE_FIRST_ACTIVE) && \
    !defined(GMM_STAGE_TRACE_ACTIVE_ORDINAL)
#define GMM_STAGE_TRACE_ACTIVE_ORDINAL 0
#endif

// Production Ascend310B4 schedule:
// - FP32 channel accumulation with one final FP16 conversion.
// - valid-row Phase-X decomposition and full-K L1 storage.
// - ping/pong weight and scale lookahead.
// - paired DINTLV scale compaction by default; optional all-legacy
//   PairReduceSum compaction can remove the V->scalar pair boundary.
// - full-tile L0C NZ->UB ND Fixpipe, with ND_PARA programmed once per core.

namespace GROUPED_MATMUL
{
    using namespace AscendC;

    using DT_Y_GMM = half;
    using DT_X_DEV_GMM = int8_t;
    using DT_WEIGHT_DEV_GMM = int8_t;
    using DT_SCALE_DEV_GMM = uint64_t;

    constexpr uint32_t MAX_L0A_SIZE_MSD = 65536;  // 64 KB
    constexpr uint32_t MAX_L0B_SIZE_MSD = 65536;  // 64 KB
    constexpr uint32_t MAX_L0C_SIZE_MSD = 131072; // 128 KiB
    constexpr uint32_t ROWS_FOR_MMAD_MSD = 16;    // Mmad M-tile
    constexpr uint32_t INT8_PER_FRAC_MSD = 512;   // bytes per fractal
    constexpr uint32_t INT8_PER_BLOCK_MSD = 32;   // bytes per block
    constexpr uint32_t PHASE_X_K_CAP_MSD = 512;   // maximum K decomposed per UB pass
    constexpr int8_t PHASE_X_LOW_OFFSET_MSD = 7;
    constexpr int16_t PHASE_X_PACKED_PAD_MSD =
        static_cast<int16_t>(0x7777);
    constexpr int16_t PHASE_X_PACKED_CORRECTION_MSD =
        static_cast<int16_t>(-26215); // packed signed-int4 0x9999 = -7
    constexpr uint32_t CUBE_COMPONENTS_PER_PASS_MSD = 3U;

#if defined(GMM_STAGE_PROFILE) || defined(GMM_STAGE_TRACE_ONE_TILE) || \
    defined(GMM_FLOOR_MODE_ACTIVE)
    // dav-l300 exposes SYS_CNT even when the public profiling wrapper is not
    // present in the installed toolkit. Exported durations are raw ticks.
    __aicore__ inline uint64_t ReadGmmProfileCounter()
    {
        uint64_t sysCnt = 0;
        asm volatile("MOV %0, SYS_CNT\n" : "+l"(sysCnt));
        return sysCnt;
    }
#endif

#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
    constexpr uint32_t EDGE_Q_BUCKETS = 8U;
    constexpr uint32_t EDGE_WAIT_HIST_BINS = 8U;
    constexpr uint32_t EDGE_M_BINS = 5U;
#endif

#if defined(GMM_STAGE_TRACE_ONE_TILE)
    constexpr uint32_t TRACE_CHANNEL_RECORDS = 16U;
    constexpr uint32_t TRACE_FIELDS_PER_CHANNEL = 16U;
    constexpr uint32_t TRACE_DIGITS = 4U;
    constexpr uint32_t TRACE_RESERVED_VALUES = 1056U;
#endif

    template <bool isZN = false>
    class GMMA8W4MSDCompute
    {
    public:
        using DTYPE_OUT = DT_Y_GMM;

    public:
        __aicore__ inline GMMA8W4MSDCompute() {}
        __aicore__ inline void Init(
            GM_ADDR x, GM_ADDR weight, GM_ADDR bias,
            GM_ADDR groupTokens, GM_ADDR scale, GM_ADDR perTokenScale,
            GM_ADDR offset, GM_ADDR logits, GM_ADDR tokenRanks,
            GM_ADDR residual, GM_ADDR y, GM_ADDR workspace,
            const GMMBaseParamsV555 *tilingData,
            const TCubeTiling *mmTilingData, TPipe *tPipeIn);
        __aicore__ inline void Process();

    private:
        __aicore__ inline void InitUbBuffer();
        __aicore__ inline void CopyXToL1ZZ(LocalTensor<int8_t> ubSrc, LocalTensor<int8_t> l1Dst,
                                           int64_t curTokenNum, int64_t curTokenAligned,
                                           uint32_t kOffset = 0, uint32_t effectiveK = 0,
                                           uint32_t l1FullK = 0);
        __aicore__ inline void LoadXInt4ToL0A(LocalTensor<int8_t> xL1,
                                              int64_t curTokenAligned,
                                              LocalTensor<int4b_t> l0aDst);
        __aicore__ inline void LoadFullQ8PlaneToL0A(
            LocalTensor<int8_t> xL1, uint32_t alignedRows,
            LocalTensor<int4b_t> l0aDst);
#ifdef GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL
        __aicore__ inline void LoadFullQ8CombinedToL0A(
            LocalTensor<int8_t> xL1, uint32_t alignedRows,
            LocalTensor<int4b_t> l0aDst);
#endif
        __aicore__ inline void PrefetchWeightToL1(uint32_t curChannel, uint32_t colBatch,
                                                  uint32_t groupIdx, LocalTensor<int8_t> wL1);
        __aicore__ inline void DecomposeX(LocalTensor<int8_t> xSrc, uint32_t count,
                                          LocalTensor<int8_t> xHighDst,
                                          LocalTensor<int8_t> xLowDst);
        __aicore__ inline void DecomposeXInt8ThreePlanePack(
            LocalTensor<int8_t> xSrc, uint32_t rowCount,
            LocalTensor<int8_t> xHighDst,
            LocalTensor<int8_t> xLowDst);
        __aicore__ inline void DecomposeXInt8ThreePlanePairStack(
            LocalTensor<int8_t> xSrc, uint32_t rowCount,
            LocalTensor<int8_t> xHighDst,
            LocalTensor<int8_t> xLowDst,
            uint32_t sourceRowStride,
            uint32_t packedRowStride);
        __aicore__ inline void DecomposeXInt8ThreePlaneSingleStack(
            LocalTensor<int8_t> xSrc, uint32_t rowCount,
            LocalTensor<int8_t> xHighDst,
            LocalTensor<int8_t> xLowDst,
            uint32_t sourceRowStride,
            uint32_t packedRowStride);
#ifdef GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL
        __aicore__ inline void DecomposeXInt8ThreePlanePairStackCombined(
            LocalTensor<int8_t> xSrc, uint32_t rowCount,
            LocalTensor<int8_t> packedDst,
            uint32_t sourceRowStride,
            uint32_t packedRowStride,
            uint32_t packedPairOffset);
#endif
        __aicore__ inline void LoadWeightToL0B(
            LocalTensor<int8_t> wL1, LocalTensor<int4b_t> l0bDst,
            uint32_t curColCount);
        __aicore__ inline void LoadWeightK128FromL1ToL0B(
            LocalTensor<int8_t> wL1, uint32_t directPass,
            uint32_t curColCount, LocalTensor<int4b_t> l0bDst);
        __aicore__ inline void LoadWeightDirectToL0B(
            uint32_t curChannel, uint32_t colBatch,
            uint32_t groupIdx, uint32_t directPass,
            uint32_t curColCount,
            LocalTensor<int4b_t> l0bDst);
        __aicore__ inline uint32_t DirectB2K128LoadCommandCount(
            uint32_t curColCount);
        __aicore__ inline void DequantAndAccumulateMSD(
            uint32_t curTokenAligned, uint32_t curColCount,
            bool isFirstChannel,
            LocalTensor<int32_t> l0cHigh, LocalTensor<int32_t> l0cLow,
            LocalTensor<int32_t> l0cWColSum);
        __aicore__ inline uint64_t DeqScalarBits(float scale);
        __aicore__ inline void DequantAndAccumulateScalarFp16(
            uint32_t curTokenNum, uint32_t curTokenAligned,
            uint32_t curColCount,
            bool isFirstChannel, bool isFinalChannel,
            int64_t tokenGmOffset,
            LocalTensor<int32_t> l0cHigh,
            LocalTensor<int32_t> l0cLow);
#if defined(GMM_EARLY_HIGH_FIXPIPE_OVERLAP)
        __aicore__ inline void StartHighFixpipeEarly(
            uint32_t curTokenNum, uint32_t curTokenAligned,
            uint32_t curColCount, LocalTensor<int32_t> l0cHigh);
#endif
        __aicore__ inline void CopyRawFromL0C(
            uint16_t mTurns, uint16_t nGroups,
            LocalTensor<int32_t> l0c, bool releaseL0c);
        __aicore__ inline void AccumulateCombinedInt32(
            uint32_t curTokenAligned, uint32_t curColCount,
            bool isFirstChannel);
        __aicore__ inline void ScaleNzFp32(
            uint16_t mTurns, uint16_t nGroups,
            LocalTensor<float> data);
        __aicore__ inline void CompactScaleFp32To(
            uint32_t curColCount,
            LocalTensor<uint64_t> packedScale,
            LocalTensor<float> compactScale);
        __aicore__ inline void CompactScalePairFp32(
            uint32_t curColCount,
            LocalTensor<uint64_t> firstPackedScale,
            LocalTensor<uint64_t> secondPackedScale);
        __aicore__ inline void CompactScalePairReduceFp32To(
            uint32_t curColCount,
            LocalTensor<uint64_t> packedScale,
            LocalTensor<float> compactScale);
        __aicore__ inline void SignalScaleCompactVs();
        __aicore__ inline void WaitScaleCompactVs();
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL) || \
    defined(GMM_STAGE_TRACE_ONE_TILE)
        __aicore__ inline void FixpipeToVector(uint32_t component);
#else
        __aicore__ inline void FixpipeToVector();
#endif
        __aicore__ inline void ReleaseRawFromVector();
#if defined(GMM_STAGE_PROFILE)
        __aicore__ inline void WriteStageProfileField(
            uint32_t fieldIndex, uint64_t value);
        __aicore__ inline void WriteStageProfile(
            uint64_t profileTotalCycles,
            uint64_t profileSetupCycles,
            uint64_t profilePhaseXCycles,
            uint64_t profileChannelBodyCycles,
            uint64_t profileWeightL0Cycles,
            uint64_t profileCubeCycles,
            uint64_t profileDequantCycles,
            uint64_t profilePostprocessCycles,
            uint64_t profileCopyOutCycles,
            uint64_t profileFinalDrainCycles,
            uint64_t profileUnattributedCycles,
            uint64_t profileClockReadCycles,
            uint64_t profileIterationCount,
            uint64_t profileColBatchCount,
            uint64_t profileChannelCount,
            uint64_t profilePhaseXSliceCount,
            uint64_t profileTokenCount);
#endif
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
        __aicore__ inline void ProfileEdgeWeightIssued(
            uint64_t bytes, uint32_t commands);
        __aicore__ inline void ProfileEdgeWeightReady(
            uint32_t channel, event_t eventId);
        __aicore__ inline void ProfileEdgeScaleIssued(uint32_t slot);
        __aicore__ inline void ProfileEdgeScaleReady(uint32_t slot);
        __aicore__ inline void ProfileEdgeWaitHistogram(uint64_t ticks);
        __aicore__ inline uint32_t ProfileEdgeMBin(uint32_t rows);
#endif
#if defined(GMM_STAGE_TRACE_ONE_TILE)
        __aicore__ inline void WriteTraceValue(
            uint32_t valueIndex, uint64_t value);
        __aicore__ inline void TraceStamp(
            uint32_t record, uint32_t field);
        __aicore__ inline bool TraceRecordEnabled(uint32_t record) const;
#endif
#if defined(GMM_FLOOR_MODE_ACTIVE)
        __aicore__ inline void WriteFloorField(
            uint32_t fieldIndex, uint64_t value);
        __aicore__ inline void WriteFloorReport(
            uint32_t mode, uint64_t elapsed,
            uint64_t tiles, uint64_t colBatches,
            uint64_t channels, uint64_t primaryCommands,
            uint64_t primaryBytes, uint64_t logicalTokens,
            uint64_t secondaryCommands, uint64_t secondaryBytes,
            uint64_t workUnits);
        __aicore__ inline void RunFloor();
        __aicore__ inline void LoadWeightDirectToL0BMinPayload(
            uint32_t curChannel, uint32_t colBatch,
            uint32_t groupIdx, uint32_t directPass,
            uint32_t curColCount,
            LocalTensor<int4b_t> l0bDst);
        __aicore__ inline void LoadWeightDirectToL0BK128Contiguous(
            uint64_t gmByteOffset, uint32_t curColCount,
            LocalTensor<int4b_t> l0bDst);
#endif
        __aicore__ inline void LoadWeightDirectK64ToL0B(
            uint32_t curChannel, uint32_t nStart,
            uint32_t groupIdx, uint32_t k64Pass,
            uint32_t curColCount,
            LocalTensor<int4b_t> l0bDst);
#if defined(GMM_FLOOR_MODE_ACTIVE)
        __aicore__ inline void LoadWeightDirectK64ToL0BMinPayload(
            uint32_t curChannel, uint32_t nStart,
            uint32_t groupIdx, uint32_t k64Pass,
            LocalTensor<int4b_t> l0bDst);
        __aicore__ inline void LoadWeightDirectK128FullNToL0B(
            uint32_t curChannel, uint32_t groupIdx,
            uint32_t k128Pass,
            LocalTensor<int4b_t> l0bDst);
        __aicore__ inline void SetupFloorPhaseX();
        __aicore__ inline void LoadFloorPhaseXTile(
            uint32_t rows, uint32_t alignedRows,
            int64_t tokenOffset);
#endif

    private:
        // GM tensors
        GlobalTensor<DT_X_DEV_GMM> xGm;           // X [M, K] int8
        GlobalTensor<DT_WEIGHT_DEV_GMM> weightGm; // W [E, K, N/2] int4 packed (I4ZN)
        GlobalTensor<DT_SCALE_DEV_GMM> scaleGm;   // scale [E, Q, N] int64 (fp32 in low 32 bits)
        GlobalTensor<half> perTokenScaleGm;       // [M] float
        GlobalTensor<int32_t> groupTokensGm;      // [E] per-expert token counts
        GlobalTensor<DTYPE_OUT> yGm;              // Y [M, N] fp16

        // L0 buffers
        TBuf<TPosition::A2> l0aBuf_;    // L0A: x_high, x_low, ones (3 regions)
        TBuf<TPosition::B2> l0bBuf_;    // L0B: weight (single region)
        TBuf<QuePosition::CO1> l0cBuf_; // L0C: C_high, C_low, wColSum (3 regions)

        // L1 buffers
        TBuf<TPosition::A1> xHighL1_; // x_high int4b_t ZZ [Q channels × M_a × K_ch/2]
        TBuf<TPosition::A1> xLowL1_;  // x_low int4b_t ZZ [Q channels × M_a × K_ch/2]
        TBuf<TPosition::A1> onesL1_;  // all-1 int4b_t ZZ [M_a × K_ch/2] for ΣW Mmad
        TBuf<TPosition::B1> wL1Ping_; // W int4b_t [K_ch × Nb/2] — even channels
        TBuf<TPosition::B1> wL1Pong_; // W int4b_t [K_ch × Nb/2] — odd channels
        // UB arena (single VECCALC buffer, carved by offsets in InitUbBuffer)
        TBuf<TPosition::VECCALC> ubBuf_;

        // Phase X workspace (full-K X decomposition, aliased with Phase D)
        LocalTensor<int8_t> transLT_;  // X int8 source / half scratch (ping)
        LocalTensor<int8_t> xSrcPong_; // X int8 source (pong, double-buffer)
        LocalTensor<int8_t> trans2LT_; // x_high int4b_t output
        LocalTensor<int8_t> trans3LT_; // x_low int4b_t output / And scratch
        LocalTensor<int8_t> maskLT_;   // legacy/floor alias; production uses a register mask

        // Phase D workspace (aliases Phase X region).
        // tmpInt32 is one complete raw NZ tile. tmpAccumInt32/tmpAccumFp32
        // hold the exact fused integer accumulation and its converted value.
        LocalTensor<int32_t> tmpInt32LT_;
        LocalTensor<int32_t> tmpAccumInt32LT_;
        LocalTensor<float> tmpAccumFp32LT_;
        LocalTensor<uint64_t> scaleInt64LT_; // packed fp32 scale from GM
        LocalTensor<uint64_t> scaleInt64PongLT_;
        LocalTensor<float> scaleFp32LT_;     // compact fp32 scales, one per N column
        LocalTensor<float> scaleFp32PongLT_; // compact scales for paired odd channel
        LocalTensor<float> activeScaleFp32LT_;
        LocalTensor<half> scaleFp16LT_;
        LocalTensor<half> scaleFp16PongLT_;
        LocalTensor<half> activeScaleFp16LT_;

        // Floor-only scratch alias. Production reads the at-most 16 values
        // directly from GM in the final scalar loop.
        LocalTensor<half> perTokenScaleLT_;
        // Historical name; the numerical consumer uses its FP16 view.
        LocalTensor<float> fp32OutputLT_;

        // Tiling parameters
        uint32_t coreIdx;
        uint32_t groupNum_;   // E: number of expert groups
        uint32_t weightK_;    // K_ch = K / Q
        uint32_t weightCol_;  // N: total output columns
        uint32_t channelNum_; // Q: quantization groups
        uint32_t xCol_;       // K = Q × K_ch
#if defined(GMM_STAGE_TRACE_ONE_TILE)
        uint32_t totalM_;     // logical output rows (trace reserve placement)
#endif
        uint32_t xColK_;      // = K_ch (stride per channel in X)

        uint16_t maxWeightColOneTurn; // Nb: columns per colBatch
        uint16_t totalColBatch;       // ceil(N / Nb)
        int64_t maxOneTurnToken;      // M tile: max tokens per iteration
        uint32_t kPerPass_;           // = K_ch (full channel K per Mmad pass)
        uint32_t phaseXK_;            // K elements decomposed per Phase-X pass

        TPipe *pipe;
        event_t scaleCompactVsEvent_;
#if defined(GMM_STAGE_PROFILE)
        uint64_t profileKernelStart_;
        uint64_t profileInitCycles_;
#endif
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
        uint64_t profileEdgeWeightIssueTs_;
        uint64_t profileEdgeScaleIssueTs_[2];
        uint64_t profileEdgeWeightWaitSum_;
        uint64_t profileEdgeWeightWaitMax_;
        uint64_t profileEdgeWeightAgeSum_;
        uint64_t profileEdgeWeightAgeMin_;
        uint64_t profileEdgeWeightAgeMax_;
        uint64_t profileEdgeL0ReuseWaitSum_;
        uint64_t profileEdgeL0ReuseWaitMax_;
        uint64_t profileEdgeL0cReuseWaitSum_;
        uint64_t profileEdgeL0cReuseWaitMax_;
        uint64_t profileEdgeScaleWaitSum_;
        uint64_t profileEdgeScaleWaitMax_;
        uint64_t profileEdgeScaleAgeSum_;
        uint64_t profileEdgeFixpipeWait_[3];
#if defined(GMM_STAGE_PROFILE_FIXPIPE_BY_M)
        uint64_t profileEdgeFixpipeWaitByM_[2][EDGE_M_BINS];
        uint64_t profileEdgeFixpipeWaitMaxByM_[2][EDGE_M_BINS];
        uint32_t profileEdgeCurrentMBin_;
#if defined(GMM_STAGE_PROFILE_FIXPIPE_RELAY_SPLIT)
        uint64_t profileEdgeHighFixToMWaitByM_[EDGE_M_BINS];
        uint64_t profileEdgeHighFixToMWaitMaxByM_[EDGE_M_BINS];
        uint64_t profileEdgeHighMToVWaitByM_[EDGE_M_BINS];
        uint64_t profileEdgeHighMToVWaitMaxByM_[EDGE_M_BINS];
#if defined(GMM_STAGE_PROFILE_FIXPIPE_ACQUIRE_SPLIT)
        uint64_t profileEdgeHighRawVToMWaitByM_[EDGE_M_BINS];
        uint64_t profileEdgeHighRawVToMWaitMaxByM_[EDGE_M_BINS];
        uint64_t profileEdgeHighL0cMToFixWaitByM_[EDGE_M_BINS];
        uint64_t profileEdgeHighL0cMToFixWaitMaxByM_[EDGE_M_BINS];
#endif
#endif
#endif
        uint64_t profileEdgeChannelAccumulate_;
        uint64_t profileEdgeFinalScale_;
        uint64_t profileEdgeCopyoutReuseWait_;
        uint64_t profileEdgeWeightWaitByQ_[EDGE_Q_BUCKETS];
        uint64_t profileEdgeWeightAgeByQ_[EDGE_Q_BUCKETS];
        uint64_t profileEdgeWaitHist_[EDGE_WAIT_HIST_BINS];
        uint64_t profileEdgeTileCountByM_[EDGE_M_BINS];
        uint64_t profileEdgeChannelCyclesByM_[EDGE_M_BINS];
        uint64_t profileEdgeWeightGmL1Commands_;
        uint64_t profileEdgeWeightGmL1Bytes_;
        uint64_t profileEdgeXL1L0ACommands_;
        uint64_t profileEdgeXL1L0ABytes_;
        uint64_t profileEdgeFixpipeCommands_;
        uint64_t profileEdgeMmadCommands_;
        uint64_t profileEdgeLogicalCubeMacs_;
        uint64_t profileEdgePhysicalCubeMacs_;
        uint64_t profileEdgeLogicalRows_;
        uint64_t profileEdgePhysicalRows_;
        uint64_t profileEdgeDistinctActiveExperts_;
        uint64_t profileEdgeMultiTileExperts_;
        uint64_t profileEdgeRedundantTileWeightReads_;
#endif
#if defined(GMM_STAGE_TRACE_ONE_TILE)
        uint64_t traceOriginTs_;
        uint64_t traceOutputBase_;
        uint32_t traceActiveRecord_;
        bool traceTileActive_;
#if defined(GMM_STAGE_TRACE_FIRST_ACTIVE)
        bool traceTileCaptured_;
        uint32_t traceActiveTileOrdinal_;
#endif
#endif
    };

    // ============================================================
    // Init
    // ============================================================
    template <bool isZN>
    __aicore__ inline void GMMA8W4MSDCompute<isZN>::Init(
        GM_ADDR x, GM_ADDR weight, GM_ADDR bias,
        GM_ADDR groupTokens, GM_ADDR scale, GM_ADDR perTokenScale,
        GM_ADDR offset, GM_ADDR logits, GM_ADDR tokenRanks,
        GM_ADDR residual, GM_ADDR y, GM_ADDR workspace,
        const GMMBaseParamsV555 *tilingData,
        const TCubeTiling *mmTilingData, TPipe *tPipeIn)
    {
#if defined(GMM_STAGE_PROFILE)
        profileKernelStart_ = ReadGmmProfileCounter();
        profileInitCycles_ = 0;
#endif
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
        profileEdgeWeightIssueTs_ = 0;
        profileEdgeScaleIssueTs_[0] = 0;
        profileEdgeScaleIssueTs_[1] = 0;
        profileEdgeWeightWaitSum_ = 0;
        profileEdgeWeightWaitMax_ = 0;
        profileEdgeWeightAgeSum_ = 0;
        profileEdgeWeightAgeMin_ = ~0ULL;
        profileEdgeWeightAgeMax_ = 0;
        profileEdgeL0ReuseWaitSum_ = 0;
        profileEdgeL0ReuseWaitMax_ = 0;
        profileEdgeL0cReuseWaitSum_ = 0;
        profileEdgeL0cReuseWaitMax_ = 0;
        profileEdgeScaleWaitSum_ = 0;
        profileEdgeScaleWaitMax_ = 0;
        profileEdgeScaleAgeSum_ = 0;
        profileEdgeChannelAccumulate_ = 0;
        profileEdgeFinalScale_ = 0;
        profileEdgeCopyoutReuseWait_ = 0;
        profileEdgeWeightGmL1Commands_ = 0;
        profileEdgeWeightGmL1Bytes_ = 0;
        profileEdgeXL1L0ACommands_ = 0;
        profileEdgeXL1L0ABytes_ = 0;
        profileEdgeFixpipeCommands_ = 0;
        profileEdgeMmadCommands_ = 0;
        profileEdgeLogicalCubeMacs_ = 0;
        profileEdgePhysicalCubeMacs_ = 0;
        profileEdgeLogicalRows_ = 0;
        profileEdgePhysicalRows_ = 0;
        profileEdgeDistinctActiveExperts_ = 0;
        profileEdgeMultiTileExperts_ = 0;
        profileEdgeRedundantTileWeightReads_ = 0;
        for (uint32_t i = 0; i < 3U; i++)
            profileEdgeFixpipeWait_[i] = 0;
        for (uint32_t i = 0; i < EDGE_Q_BUCKETS; i++)
        {
            profileEdgeWeightWaitByQ_[i] = 0;
            profileEdgeWeightAgeByQ_[i] = 0;
        }
        for (uint32_t i = 0; i < EDGE_WAIT_HIST_BINS; i++)
            profileEdgeWaitHist_[i] = 0;
        for (uint32_t i = 0; i < EDGE_M_BINS; i++)
        {
            profileEdgeTileCountByM_[i] = 0;
            profileEdgeChannelCyclesByM_[i] = 0;
#if defined(GMM_STAGE_PROFILE_FIXPIPE_BY_M)
            profileEdgeFixpipeWaitByM_[0][i] = 0;
            profileEdgeFixpipeWaitByM_[1][i] = 0;
            profileEdgeFixpipeWaitMaxByM_[0][i] = 0;
            profileEdgeFixpipeWaitMaxByM_[1][i] = 0;
#if defined(GMM_STAGE_PROFILE_FIXPIPE_RELAY_SPLIT)
            profileEdgeHighFixToMWaitByM_[i] = 0;
            profileEdgeHighFixToMWaitMaxByM_[i] = 0;
            profileEdgeHighMToVWaitByM_[i] = 0;
            profileEdgeHighMToVWaitMaxByM_[i] = 0;
#if defined(GMM_STAGE_PROFILE_FIXPIPE_ACQUIRE_SPLIT)
            profileEdgeHighRawVToMWaitByM_[i] = 0;
            profileEdgeHighRawVToMWaitMaxByM_[i] = 0;
            profileEdgeHighL0cMToFixWaitByM_[i] = 0;
            profileEdgeHighL0cMToFixWaitMaxByM_[i] = 0;
#endif
#endif
#endif
        }
#if defined(GMM_STAGE_PROFILE_FIXPIPE_BY_M)
        profileEdgeCurrentMBin_ = 0;
#endif
#endif
#if defined(GMM_STAGE_TRACE_ONE_TILE)
        traceOriginTs_ = 0;
        traceOutputBase_ = 0;
        traceActiveRecord_ = 0;
        traceTileActive_ = false;
#if defined(GMM_STAGE_TRACE_FIRST_ACTIVE)
        traceTileCaptured_ = false;
        traceActiveTileOrdinal_ = 0;
#endif
#endif
        pipe = tPipeIn;
        (void)bias;
        (void)offset;
        (void)logits;
        (void)tokenRanks;
        (void)residual;
        (void)workspace;
        (void)mmTilingData;

        coreIdx = GetBlockIdx();
        groupNum_ = tilingData->groupNum;

        weightCol_ = static_cast<uint32_t>(tilingData->n);
#if defined(GMM_STAGE_TRACE_ONE_TILE)
        totalM_ = static_cast<uint32_t>(tilingData->m);
#endif
        channelNum_ = static_cast<uint32_t>(tilingData->quantGroupNum);
        uint32_t totalK = static_cast<uint32_t>(tilingData->k);
        weightK_ = totalK / channelNum_;
        xCol_ = totalK;
        xColK_ = weightK_;

        maxOneTurnToken = static_cast<int64_t>(tilingData->maxOneTurnToken);
        maxWeightColOneTurn = static_cast<uint16_t>(tilingData->maxWeightColOneTurn);
        totalColBatch = static_cast<uint16_t>(tilingData->totalColBatch);
        kPerPass_ = weightK_;
        phaseXK_ = kPerPass_ < PHASE_X_K_CAP_MSD
                         ? kPerPass_
                         : PHASE_X_K_CAP_MSD;

        xGm.SetGlobalBuffer((__gm__ DT_X_DEV_GMM *)x);
        weightGm.SetGlobalBuffer((__gm__ DT_WEIGHT_DEV_GMM *)weight);
        scaleGm.SetGlobalBuffer((__gm__ DT_SCALE_DEV_GMM *)scale);
        perTokenScaleGm.SetGlobalBuffer((__gm__ half *)perTokenScale);
        yGm.SetGlobalBuffer((__gm__ DTYPE_OUT *)y);
        groupTokensGm.SetGlobalBuffer((__gm__ int32_t *)groupTokens);

        uint32_t mAligned = AlignUp(
            static_cast<uint32_t>(maxOneTurnToken),
            static_cast<uint32_t>(ROWS_FOR_MMAD_MSD));
        pipe->InitBuffer(l0aBuf_, MAX_L0A_SIZE_MSD);
        pipe->InitBuffer(l0bBuf_, MAX_L0B_SIZE_MSD);
        pipe->InitBuffer(l0cBuf_, MAX_L0C_SIZE_MSD);

        uint32_t wL1Size = kPerPass_ * maxWeightColOneTurn / 2;
        uint32_t xDecompL1Size = mAligned * xCol_ / 2;
        uint32_t onesL1Size = mAligned * kPerPass_ / 2;

#if defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL)
        // H and L are one contiguous 64-fractal row-scattered allocation.
        pipe->InitBuffer(xHighL1_, xDecompL1Size * 2U);
#else
        pipe->InitBuffer(xHighL1_, xDecompL1Size);
        pipe->InitBuffer(xLowL1_, xDecompL1Size);
#endif
        pipe->InitBuffer(onesL1_, onesL1Size);
#if defined(GMM_NEEDS_WEIGHT_L1_FLOOR)
        pipe->InitBuffer(wL1Ping_, wL1Size);
        pipe->InitBuffer(wL1Pong_, wL1Size);
#else
        (void)wL1Size;
#endif
        InitUbBuffer();
#if defined(GMM_STAGE_PROFILE)
        profileInitCycles_ =
            ReadGmmProfileCounter() - profileKernelStart_;
#endif
    }

#if defined(GMM_STAGE_PROFILE)
    // Store uint64 counters as four exactly representable FP16 base-2048
    // digits. This preserves the low 44 bits without device-side logging.
    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::WriteStageProfileField(
        uint32_t fieldIndex, uint64_t value)
    {
        constexpr uint32_t PROFILE_HEADER_VALUES = 4U;
        constexpr uint32_t PROFILE_DIGITS = 4U;
        constexpr uint32_t PROFILE_DIGIT_BITS = 11U;
        constexpr uint64_t PROFILE_DIGIT_MASK =
            (1ULL << PROFILE_DIGIT_BITS) - 1ULL;
        uint32_t outputOffset =
            PROFILE_HEADER_VALUES + fieldIndex * PROFILE_DIGITS;
        for (uint32_t digit = 0; digit < PROFILE_DIGITS; digit++)
        {
            uint32_t encoded = static_cast<uint32_t>(
                (value >> (digit * PROFILE_DIGIT_BITS)) &
                PROFILE_DIGIT_MASK);
            yGm.SetValue(
                outputOffset + digit,
                static_cast<half>(static_cast<int>(encoded)));
        }
    }

    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::WriteStageProfile(
        uint64_t profileTotalCycles,
        uint64_t profileSetupCycles,
        uint64_t profilePhaseXCycles,
        uint64_t profileChannelBodyCycles,
        uint64_t profileWeightL0Cycles,
        uint64_t profileCubeCycles,
        uint64_t profileDequantCycles,
        uint64_t profilePostprocessCycles,
        uint64_t profileCopyOutCycles,
        uint64_t profileFinalDrainCycles,
        uint64_t profileUnattributedCycles,
        uint64_t profileClockReadCycles,
        uint64_t profileIterationCount,
        uint64_t profileColBatchCount,
        uint64_t profileChannelCount,
        uint64_t profilePhaseXSliceCount,
        uint64_t profileTokenCount)
    {
#if defined(GMM_STAGE_PROFILE_FIXPIPE_ACQUIRE_SPLIT)
        constexpr uint32_t PROFILE_VERSION = 13U;
        constexpr uint32_t PROFILE_FIELD_COUNT = 143U;
        constexpr uint32_t PROFILE_EXPERT_FIELD_BASE = 140U;
#elif defined(GMM_STAGE_PROFILE_FIXPIPE_RELAY_SPLIT)
        constexpr uint32_t PROFILE_VERSION = 12U;
        constexpr uint32_t PROFILE_FIELD_COUNT = 123U;
        constexpr uint32_t PROFILE_EXPERT_FIELD_BASE = 120U;
#elif defined(GMM_STAGE_PROFILE_FIXPIPE_BY_M)
        constexpr uint32_t PROFILE_VERSION = 11U;
        constexpr uint32_t PROFILE_FIELD_COUNT = 103U;
        constexpr uint32_t PROFILE_EXPERT_FIELD_BASE = 100U;
#elif defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
        constexpr uint32_t PROFILE_VERSION = 10U;
        constexpr uint32_t PROFILE_FIELD_COUNT = 83U;
        constexpr uint32_t PROFILE_EXPERT_FIELD_BASE = 80U;
#else
        constexpr uint32_t PROFILE_VERSION = 1U;
        constexpr uint32_t PROFILE_FIELD_COUNT = 19U;
#endif
        constexpr uint64_t PROFILE_CONFIG_BITS =
            0x310B000001ULL
#if defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL)
            | (1ULL << 8U)
#endif
#if defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL_ONE_MTE1)
            | (1ULL << 9U)
#endif
#if defined(GMM_WEIGHT_DIRECT_B2_K128_CROSS_CHANNEL_LOOKAHEAD)
            | (1ULL << 12U)
#endif
#if defined(GMM_WEIGHT_DIRECT_B2_K128_CROSS_CHANNEL_POST_CUBE_ISSUE)
            | (1ULL << 13U)
#endif
#if defined(GMM_WEIGHT_DIRECT_B2_K128_SINGLE_LOAD_PROBE)
            | (1ULL << 14U)
#endif
            | (1ULL << 15U)
            | (1ULL << 16U)
#if defined(GMM_EARLY_HIGH_FIXPIPE_OVERLAP)
            | (1ULL << 17U)
#endif
#if defined(GMM_SCALE_COMPACT_EARLY_FP16)
            | (1ULL << 18U)
#endif
#if defined(GMM_CROSS_TILE_X_PREFETCH)
            | (1ULL << 19U)
#endif
#if defined(GMM_CROSS_TILE_B2_Q0_PRELOAD)
            | (1ULL << 20U)
#endif
#if defined(GMM_CROSS_TILE_SCALE_Q01_PRELOAD)
            | (1ULL << 21U)
#endif
            ;

        yGm.SetValue(0, static_cast<half>(static_cast<int>(310)));
        yGm.SetValue(
            1, static_cast<half>(static_cast<int>(PROFILE_VERSION)));
        yGm.SetValue(
            2, static_cast<half>(static_cast<int>(PROFILE_FIELD_COUNT)));
        yGm.SetValue(3, static_cast<half>(static_cast<int>(0)));
        WriteStageProfileField(0, profileTotalCycles);
        WriteStageProfileField(1, profileInitCycles_);
        WriteStageProfileField(2, profileSetupCycles);
        WriteStageProfileField(3, profilePhaseXCycles);
        WriteStageProfileField(4, profileChannelBodyCycles);
        WriteStageProfileField(5, profileWeightL0Cycles);
        WriteStageProfileField(6, profileCubeCycles);
        WriteStageProfileField(7, profileDequantCycles);
        WriteStageProfileField(8, profilePostprocessCycles);
        WriteStageProfileField(9, profileCopyOutCycles);
        WriteStageProfileField(10, profileFinalDrainCycles);
        WriteStageProfileField(11, profileUnattributedCycles);
        WriteStageProfileField(12, profileClockReadCycles);
        WriteStageProfileField(13, profileIterationCount);
        WriteStageProfileField(14, profileColBatchCount);
        WriteStageProfileField(15, profileChannelCount);
        WriteStageProfileField(16, profilePhaseXSliceCount);
        WriteStageProfileField(17, profileTokenCount);
        WriteStageProfileField(18, PROFILE_CONFIG_BITS);
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
        if (profileEdgeWeightAgeMin_ == ~0ULL)
            profileEdgeWeightAgeMin_ = 0ULL;
        WriteStageProfileField(19, profileEdgeWeightWaitSum_);
        WriteStageProfileField(20, profileEdgeWeightWaitMax_);
        WriteStageProfileField(21, profileEdgeWeightAgeSum_);
        WriteStageProfileField(22, profileEdgeWeightAgeMin_);
        WriteStageProfileField(23, profileEdgeWeightAgeMax_);
        WriteStageProfileField(24, profileEdgeL0ReuseWaitSum_);
        WriteStageProfileField(25, profileEdgeL0ReuseWaitMax_);
        WriteStageProfileField(26, profileEdgeL0cReuseWaitSum_);
        WriteStageProfileField(27, profileEdgeL0cReuseWaitMax_);
        WriteStageProfileField(28, profileEdgeScaleWaitSum_);
        WriteStageProfileField(29, profileEdgeScaleWaitMax_);
        WriteStageProfileField(30, profileEdgeScaleAgeSum_);
        WriteStageProfileField(31, profileEdgeFixpipeWait_[0]);
        WriteStageProfileField(32, profileEdgeFixpipeWait_[1]);
        WriteStageProfileField(33, profileEdgeFixpipeWait_[2]);
        WriteStageProfileField(34, profileEdgeChannelAccumulate_);
        WriteStageProfileField(35, profileEdgeFinalScale_);
        WriteStageProfileField(36, profileEdgeCopyoutReuseWait_);
        for (uint32_t i = 0; i < EDGE_Q_BUCKETS; i++)
            WriteStageProfileField(
                37U + i, profileEdgeWeightWaitByQ_[i]);
        for (uint32_t i = 0; i < EDGE_Q_BUCKETS; i++)
            WriteStageProfileField(
                45U + i, profileEdgeWeightAgeByQ_[i]);
        for (uint32_t i = 0; i < EDGE_WAIT_HIST_BINS; i++)
            WriteStageProfileField(
                53U + i, profileEdgeWaitHist_[i]);
        for (uint32_t i = 0; i < EDGE_M_BINS; i++)
            WriteStageProfileField(
                61U + i, profileEdgeTileCountByM_[i]);
        for (uint32_t i = 0; i < EDGE_M_BINS; i++)
            WriteStageProfileField(
                66U + i, profileEdgeChannelCyclesByM_[i]);
        WriteStageProfileField(71, profileEdgeWeightGmL1Commands_);
        WriteStageProfileField(72, profileEdgeWeightGmL1Bytes_);
        WriteStageProfileField(73, profileEdgeXL1L0ACommands_);
        WriteStageProfileField(74, profileEdgeXL1L0ABytes_);
        WriteStageProfileField(75, profileEdgeFixpipeCommands_);
        WriteStageProfileField(76, profileEdgeMmadCommands_);
        WriteStageProfileField(77, profileEdgeLogicalCubeMacs_);
        WriteStageProfileField(78, profileEdgePhysicalCubeMacs_);
        WriteStageProfileField(
            79, (profileEdgePhysicalRows_ << 22U) |
                    profileEdgeLogicalRows_);
#if defined(GMM_STAGE_PROFILE_FIXPIPE_BY_M)
        for (uint32_t bin = 0; bin < EDGE_M_BINS; bin++)
            WriteStageProfileField(
                80U + bin, profileEdgeFixpipeWaitByM_[0][bin]);
        for (uint32_t bin = 0; bin < EDGE_M_BINS; bin++)
            WriteStageProfileField(
                85U + bin,
                profileEdgeFixpipeWaitMaxByM_[0][bin]);
        for (uint32_t bin = 0; bin < EDGE_M_BINS; bin++)
            WriteStageProfileField(
                90U + bin, profileEdgeFixpipeWaitByM_[1][bin]);
        for (uint32_t bin = 0; bin < EDGE_M_BINS; bin++)
            WriteStageProfileField(
                95U + bin,
                profileEdgeFixpipeWaitMaxByM_[1][bin]);
#if defined(GMM_STAGE_PROFILE_FIXPIPE_RELAY_SPLIT)
        for (uint32_t bin = 0; bin < EDGE_M_BINS; bin++)
            WriteStageProfileField(
                100U + bin, profileEdgeHighFixToMWaitByM_[bin]);
        for (uint32_t bin = 0; bin < EDGE_M_BINS; bin++)
            WriteStageProfileField(
                105U + bin,
                profileEdgeHighFixToMWaitMaxByM_[bin]);
        for (uint32_t bin = 0; bin < EDGE_M_BINS; bin++)
            WriteStageProfileField(
                110U + bin, profileEdgeHighMToVWaitByM_[bin]);
        for (uint32_t bin = 0; bin < EDGE_M_BINS; bin++)
            WriteStageProfileField(
                115U + bin,
                profileEdgeHighMToVWaitMaxByM_[bin]);
#if defined(GMM_STAGE_PROFILE_FIXPIPE_ACQUIRE_SPLIT)
        for (uint32_t bin = 0; bin < EDGE_M_BINS; bin++)
            WriteStageProfileField(
                120U + bin, profileEdgeHighRawVToMWaitByM_[bin]);
        for (uint32_t bin = 0; bin < EDGE_M_BINS; bin++)
            WriteStageProfileField(
                125U + bin,
                profileEdgeHighRawVToMWaitMaxByM_[bin]);
        for (uint32_t bin = 0; bin < EDGE_M_BINS; bin++)
            WriteStageProfileField(
                130U + bin, profileEdgeHighL0cMToFixWaitByM_[bin]);
        for (uint32_t bin = 0; bin < EDGE_M_BINS; bin++)
            WriteStageProfileField(
                135U + bin,
                profileEdgeHighL0cMToFixWaitMaxByM_[bin]);
#endif
#endif
#endif
        WriteStageProfileField(
            PROFILE_EXPERT_FIELD_BASE,
            profileEdgeDistinctActiveExperts_);
        WriteStageProfileField(
            PROFILE_EXPERT_FIELD_BASE + 1U,
            profileEdgeMultiTileExperts_);
        WriteStageProfileField(
            PROFILE_EXPERT_FIELD_BASE + 2U,
            profileEdgeRedundantTileWeightReads_);
#endif
    }
#endif

#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::ProfileEdgeWaitHistogram(uint64_t ticks)
    {
        uint32_t bin = ticks == 0ULL ? 0U :
            ticks <= 2ULL ? 1U : ticks <= 4ULL ? 2U :
            ticks <= 8ULL ? 3U : ticks <= 12ULL ? 4U :
            ticks <= 16ULL ? 5U : ticks <= 24ULL ? 6U : 7U;
        profileEdgeWaitHist_[bin]++;
    }

    template <bool isZN>
    __aicore__ inline uint32_t
    GMMA8W4MSDCompute<isZN>::ProfileEdgeMBin(uint32_t rows)
    {
        return rows <= 4U ? 0U : rows <= 8U ? 1U :
            rows <= 12U ? 2U : rows < 16U ? 3U : 4U;
    }

    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::ProfileEdgeWeightIssued(
        uint64_t bytes, uint32_t commands)
    {
        profileEdgeWeightIssueTs_ = ReadGmmProfileCounter();
        profileEdgeWeightGmL1Bytes_ += bytes;
        profileEdgeWeightGmL1Commands_ += commands;
    }

    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::ProfileEdgeWeightReady(
        uint32_t channel, event_t eventId)
    {
        uint64_t waitBegin = ReadGmmProfileCounter();
        uint64_t age = profileEdgeWeightIssueTs_ == 0ULL
            ? 0ULL : waitBegin - profileEdgeWeightIssueTs_;
        WaitFlag<HardEvent::MTE2_M>(eventId);
        uint64_t wait = ReadGmmProfileCounter() - waitBegin;
        profileEdgeWeightWaitSum_ += wait;
        if (wait > profileEdgeWeightWaitMax_)
            profileEdgeWeightWaitMax_ = wait;
        profileEdgeWeightAgeSum_ += age;
        if (age < profileEdgeWeightAgeMin_)
            profileEdgeWeightAgeMin_ = age;
        if (age > profileEdgeWeightAgeMax_)
            profileEdgeWeightAgeMax_ = age;
        uint32_t q = channel < EDGE_Q_BUCKETS
            ? channel : EDGE_Q_BUCKETS - 1U;
        profileEdgeWeightWaitByQ_[q] += wait;
        profileEdgeWeightAgeByQ_[q] += age;
        ProfileEdgeWaitHistogram(wait);
    }

    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::ProfileEdgeScaleIssued(uint32_t slot)
    {
        profileEdgeScaleIssueTs_[slot & 1U] =
            ReadGmmProfileCounter();
    }

    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::ProfileEdgeScaleReady(uint32_t slot)
    {
        uint32_t index = slot & 1U;
        uint64_t waitBegin = ReadGmmProfileCounter();
        uint64_t issue = profileEdgeScaleIssueTs_[index];
        uint64_t age = issue == 0ULL ? 0ULL : waitBegin - issue;
        if (index == 0U)
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
        else
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
        uint64_t wait = ReadGmmProfileCounter() - waitBegin;
        profileEdgeScaleWaitSum_ += wait;
        if (wait > profileEdgeScaleWaitMax_)
            profileEdgeScaleWaitMax_ = wait;
        profileEdgeScaleAgeSum_ += age;
    }
#endif

#if defined(GMM_STAGE_TRACE_ONE_TILE)
    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::WriteTraceValue(
        uint32_t valueIndex, uint64_t value)
    {
        constexpr uint32_t DIGIT_BITS = 11U;
        constexpr uint64_t DIGIT_MASK = (1ULL << DIGIT_BITS) - 1ULL;
        uint64_t outputOffset =
            traceOutputBase_ + valueIndex * TRACE_DIGITS;
        for (uint32_t digit = 0; digit < TRACE_DIGITS; digit++)
        {
            uint32_t encoded = static_cast<uint32_t>(
                (value >> (digit * DIGIT_BITS)) & DIGIT_MASK);
            yGm.SetValue(
                outputOffset + digit,
                static_cast<half>(static_cast<int>(encoded)));
        }
    }

    template <bool isZN>
    __aicore__ inline bool
    GMMA8W4MSDCompute<isZN>::TraceRecordEnabled(uint32_t record) const
    {
        return traceTileActive_ && record < TRACE_CHANNEL_RECORDS;
    }

    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::TraceStamp(
        uint32_t record, uint32_t field)
    {
        if (!TraceRecordEnabled(record) ||
            field >= TRACE_FIELDS_PER_CHANNEL)
            return;
        uint64_t stamp = ReadGmmProfileCounter() - traceOriginTs_;
        uint32_t valueIndex = 4U +
            record * TRACE_FIELDS_PER_CHANNEL + field;
        WriteTraceValue(valueIndex, stamp);
    }
#endif

    // ============================================================
    // InitUbBuffer — UB layout for MSD
    //
    // Exact-fit persistent layout:
    // FP16 output [M*Nb*2] and packed scale [Nb*8]. The mask is a vector
    // register and perToken is read directly from GM at final scaling.
    //
    // Workspace (alternates between phases):
    // Phase X default:
    //   xSrcPing | pad | xSrcPong | pad | trans2 | pad | trans3
    // Phase X full-row:
    //   complete X K | packed high Q | packed low Q
    // Phase D: raw int32/float NZ tile | pad |
    //          int32 accumulator
    // scaleFp32 is placed after the larger phase workspace.
    // ============================================================
    template <bool isZN>
    __aicore__ inline void GMMA8W4MSDCompute<isZN>::InitUbBuffer()
    {
        uint32_t mAligned = AlignUp(static_cast<uint32_t>(maxOneTurnToken),
                                    static_cast<uint32_t>(ROWS_FOR_MMAD_MSD));

        // The numerical path accumulates channels in FP16.  Size the
        // persistent destination by its real type and alias the dead second
        // int32 tile with the raw Fixpipe tile.  This is part of the exact
        // 122,880-byte production lifetime layout.
        uint64_t fp32OutputSize =
            static_cast<uint64_t>(maxOneTurnToken) *
            maxWeightColOneTurn * sizeof(half);
        uint64_t off_pt = fp32OutputSize;
        // Per-token scale is read directly from GM in the scalar epilogue,
        // so it has no persistent UB allocation.
        uint64_t perTokenPersistSize = 0U;

        uint64_t off_sc = off_pt + perTokenPersistSize;
        uint64_t scaleInt64Size = static_cast<uint64_t>(maxWeightColOneTurn) * sizeof(int64_t);

        uint64_t off_mask = off_sc + scaleInt64Size;
        // The active MicroAPI decomposition constructs 0x0f in a vector
        // register and never reads maskLT_.
        uint64_t maskSize = 0U;

        uint64_t off1 = off_mask + maskSize;

        uint64_t off2 = off1;

        uint64_t transWorkSize =
            static_cast<uint64_t>(mAligned) * xCol_;
        uint64_t packedQ8PlaneSize = transWorkSize / 2U;
        // Pong is unused by the whole-Q8 producer; leave it aliased with the
        // complete source image so the common tensor setup remains valid.
        uint64_t off_pong = off2;
        uint64_t off3 = off2 + transWorkSize;
        uint64_t off_t3 = off3 + packedQ8PlaneSize;
        uint64_t phaseXEnd = off_t3 + packedQ8PlaneSize;

        uint64_t off4 = off1;
        uint64_t tmpInt32Size = static_cast<uint64_t>(mAligned) * maxWeightColOneTurn * sizeof(int32_t);
        uint64_t offScaleInt64Pong = off4 + tmpInt32Size;
        // Packed-scale pong follows the raw int32 tile.  The old 4.25-KiB
        // bank pad and second int32 tile have no live production consumer.
        uint64_t off5 = off4;
        uint64_t phaseDEnd = offScaleInt64Pong + scaleInt64Size;
        uint64_t offScaleFp32 = AlignUp(
            phaseXEnd > phaseDEnd ? phaseXEnd : phaseDEnd,
            static_cast<uint64_t>(32));
        uint64_t scaleFp32Size =
            static_cast<uint64_t>(maxWeightColOneTurn) * sizeof(float);
        uint64_t ubNeeded = offScaleFp32 + scaleFp32Size;
        uint64_t offScaleFp32Pong = ubNeeded;
        ubNeeded += scaleFp32Size;
        pipe->InitBuffer(ubBuf_, static_cast<uint32_t>(ubNeeded));

        fp32OutputLT_ = ubBuf_.GetWithOffset<float>(
            static_cast<uint32_t>(fp32OutputSize / sizeof(float)), 0);
        // Floor-only helpers still name this tensor.  Alias it onto packed
        // scale pong; the numerical production path reads the value from GM.
        perTokenScaleLT_ = ubBuf_.GetWithOffset<half>(
            maxOneTurnToken, static_cast<int64_t>(offScaleInt64Pong));

        scaleInt64LT_ = ubBuf_.GetWithOffset<uint64_t>(
            static_cast<uint32_t>(scaleInt64Size / sizeof(uint64_t)), static_cast<int64_t>(off_sc));
        scaleInt64PongLT_ =
            ubBuf_.GetWithOffset<uint64_t>(
                static_cast<uint32_t>(
                    scaleInt64Size / sizeof(uint64_t)),
                static_cast<int64_t>(offScaleInt64Pong));
        scaleFp16LT_ = scaleInt64LT_.ReinterpretCast<half>();
        scaleFp16PongLT_ =
            scaleInt64PongLT_.ReinterpretCast<half>();

        // Legacy/floor helpers may still name maskLT_, but the live MicroAPI
        // path uses a register mask.  Alias the dead tensor onto Phase-X.
        maskLT_ = ubBuf_.GetWithOffset<int8_t>(
            mAligned * phaseXK_, static_cast<int64_t>(off_mask));

        transLT_ = ubBuf_.GetWithOffset<int8_t>(
            static_cast<uint32_t>(ubNeeded - off2), static_cast<int64_t>(off2));
        xSrcPong_ = ubBuf_.GetWithOffset<int8_t>(
            static_cast<uint32_t>(transWorkSize), static_cast<int64_t>(off_pong));
        trans2LT_ = ubBuf_.GetWithOffset<int8_t>(
            static_cast<uint32_t>(ubNeeded - off3), static_cast<int64_t>(off3));
        trans3LT_ = ubBuf_.GetWithOffset<int8_t>(
            static_cast<uint32_t>(ubNeeded - off_t3), static_cast<int64_t>(off_t3));

        tmpInt32LT_ = ubBuf_.GetWithOffset<int32_t>(
            static_cast<uint32_t>((ubNeeded - off4) / sizeof(int32_t)), static_cast<int64_t>(off4));
        tmpAccumInt32LT_ = ubBuf_.GetWithOffset<int32_t>(
            static_cast<uint32_t>((ubNeeded - off5) / sizeof(int32_t)),
            static_cast<int64_t>(off5));
        tmpAccumFp32LT_ = tmpAccumInt32LT_.ReinterpretCast<float>();
        scaleFp32LT_ = ubBuf_.GetWithOffset<float>(
            maxWeightColOneTurn, static_cast<int64_t>(offScaleFp32));
        scaleFp32PongLT_ = ubBuf_.GetWithOffset<float>(
            maxWeightColOneTurn,
            static_cast<int64_t>(offScaleFp32Pong));
        activeScaleFp32LT_ = scaleFp32LT_;
        activeScaleFp16LT_ = scaleFp16LT_;
    }

    // ============================================================
    // Process — main loop: group -> iter -> { Phase X } -> colBatch -> channel
    //
    // Per iteration:
    // 1. Phase X: decompose int8 X -> x_high/x_low int4b_t in L1
    // 2. Per colBatch: MTE2 prefetch weight -> channel loop -> CopyOut
    // 3. Per channel: MTE1 load L0 -> 3×Mmad -> scalar FP16 epilogue
    // 4. Adaptive only: read per-token scale directly from GM at the final
    //    channel; the established path loads it into UB before Phase X.
    //
    // Event map:
    // MTE1_M / M_MTE1 (ID0) — L0A/L0B ownership
    // MTE2_MTE1 (ID1) — weight L1 ready for MTE1
    // MTE1_MTE2 (ID0) — L1 read done, MTE2 can write next
    // V_MTE2 (ID2) — V done with scale buffer
    // MTE2_V (ID3) — established-path perTokenScale loaded
    // M_FIX (ID3) / FIX_M (ID0) — L0C ownership
    // MTE2_V (ID4) — packed scale loaded for vector compaction
    // Raw-UB proxy:
    //   V_M (ID1) / M_FIX (ID4) — vector -> Fixpipe
    //   FIX_M (ID1) / M_V (ID0) — Fixpipe -> vector
    // MTE2_V (ID5) — Phase X: X slice loaded
    // MTE3_V (ID6) — CopyOut done
    // MTE3_V (ID7) — Phase X: L1 write done
    // Direct-B2 ping/pong (K128/N512 residual or K64/N1024):
    //   M_MTE2 / MTE2_M (ID2,ID3) — B2 ping/pong ownership
    // ============================================================
    template <bool isZN>
    __aicore__ inline void GMMA8W4MSDCompute<isZN>::Process()
    {
        // Zero is the tiler's no-safe-tile sentinel.
        if (maxOneTurnToken <= 0)
            return;

        // Ascend310B4 exposes one mixed AIC/AIV core.  Keeping the execution
        // explicitly single-core avoids the old incomplete work-partition path
        // (which computed Start_iter but never used it).
        if (coreIdx != 0)
            return;
        // The packed-byte mapping is validated for K256 quantization
        // channels.  K64*N1024/2 occupies the same 32-KiB B2 bank as the
        // residual K128*N512/2 transfer.
        bool supportedNBatch = maxWeightColOneTurn == 512U ||
            (maxWeightColOneTurn == 1024U &&
             (weightCol_ & 511U) == 0U);
        if (kPerPass_ != 256U || !supportedNBatch ||
            (weightCol_ & 15U) != 0U)
            return;
        // The resident H/L layout is valid for the Q2/K512, Q3/K768 and
        // Q8/K2048 shapes used by the full model. Every channel remains K256;
        // Q3 uses a dedicated single-channel Phase-X tail below.
        bool supportedChannelGeometry =
            channelNum_ == 2U || channelNum_ == 3U ||
            channelNum_ == 8U;
        if (!supportedChannelGeometry ||
            xCol_ != channelNum_ * kPerPass_ ||
            maxOneTurnToken > ROWS_FOR_MMAD_MSD)
            return;

#if defined(GMM_FLOOR_FULL_CURRENT_LAYOUT_PIPELINE) || \
    defined(GMM_FLOOR_FULL_CURRENT_LAYOUT_PHASEX_B2_PASS0_LOOKAHEAD)
        // Unlike the synthetic floors, modes 17 and 18 deliberately fall
        // through the validated production event graph. Capture before
        // setup and report only after every normal drain has completed.
        uint64_t fullCurrentLayoutFloorStart = ReadGmmProfileCounter();
#elif defined(GMM_FLOOR_MODE_ACTIVE)
        RunFloor();
        return;
#endif

#if defined(GMM_STAGE_TRACE_ONE_TILE)
        uint64_t traceOutputElements =
            static_cast<uint64_t>(totalM_) * weightCol_;
        traceOutputBase_ = traceOutputElements > TRACE_RESERVED_VALUES
            ? traceOutputElements - TRACE_RESERVED_VALUES : 0ULL;
        WriteTraceValue(0U, 363ULL);
        WriteTraceValue(1U,
            (static_cast<uint64_t>(TRACE_FIELDS_PER_CHANNEL) << 32U) |
            1ULL);
        WriteTraceValue(2U,
            (static_cast<uint64_t>(GMM_STAGE_TRACE_ITER) << 16U) |
            static_cast<uint64_t>(GMM_STAGE_TRACE_GROUP));
        WriteTraceValue(3U,
            (static_cast<uint64_t>(channelNum_) << 32U) |
            static_cast<uint64_t>(totalColBatch));
#endif
#if defined(GMM_STAGE_PROFILE)
        uint64_t profileSetupCycles = 0;
        uint64_t profilePhaseXCycles = 0;
        uint64_t profileChannelBodyCycles = 0;
        uint64_t profileWeightL0Cycles = 0;
        uint64_t profileCubeCycles = 0;
        uint64_t profileDequantCycles = 0;
        uint64_t profilePostprocessCycles = 0;
        uint64_t profileCopyOutCycles = 0;
        uint64_t profileFinalDrainCycles = 0;
        uint64_t profileIterationCount = 0;
        uint64_t profileColBatchCount = 0;
        uint64_t profileChannelCount = 0;
        uint64_t profilePhaseXSliceCount = 0;
        uint64_t profileTokenCount = 0;
        uint64_t profileClockReadStart = ReadGmmProfileCounter();
        uint64_t profileClockReadCycles =
            ReadGmmProfileCounter() - profileClockReadStart;
        uint64_t profileStageStart = ReadGmmProfileCounter();
#endif

        // ND_PARA is a stateful dav-l300 SPR. No other path in this kernel
        // changes it, so one write covers every full-tile NZ2ND transfer.
        SetFixpipeNz2ndFlag(1, 0, 0);

        // The live MicroAPI decomposition creates its nibble mask in a
        // register, so no persistent UB mask or initialization is needed.
        uint32_t mAligned = AlignUp(static_cast<uint32_t>(maxOneTurnToken),
                                    static_cast<uint32_t>(ROWS_FOR_MMAD_MSD));

        // The radix-7 identity needs one fixed signed-int4 -7 correction
        // plane per K pass.
        // Fill the full-K image in L1 a slice at a time. This keeps its
        // UB source bounded when K_ch is larger than the Phase-X cap.
        uint32_t onesSliceBytes = mAligned * phaseXK_ / 2;
        LocalTensor<int16_t> onesTmp16 = transLT_.ReinterpretCast<int16_t>();
        Duplicate<int16_t>(
            onesTmp16,
            PHASE_X_PACKED_CORRECTION_MSD,
            onesSliceBytes / 2);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        LocalTensor<int8_t> onesL1 = onesL1_.Get<int8_t>();
        for (uint32_t kOffset = 0; kOffset < kPerPass_;
             kOffset += phaseXK_)
        {
            uint32_t effectiveK =
                kPerPass_ - kOffset < phaseXK_
                    ? kPerPass_ - kOffset
                    : phaseXK_;
            CopyXToL1ZZ(
                transLT_, onesL1,
                static_cast<int64_t>(mAligned),
                static_cast<int64_t>(mAligned),
                kOffset, effectiveK);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

        // === PRIME: seed pipelined event counters (consumed by first iteration) ===
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0); // L0 initially free
        SetFlag<HardEvent::FIX_M>(EVENT_ID0); // L0C initially free
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2); // scale UB initially free
        SetFlag<HardEvent::V_MTE2>(EVENT_ID5); // second packed-scale UB slot
        SetFlag<HardEvent::MTE3_V>(EVENT_ID6); // CopyOut buffer initially free
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0); // aliased UB arena initially free
        SetFlag<HardEvent::V_M>(EVENT_ID1); // raw dequant tile initially free
        // Both B2 banks begin producer-owned. MTE2 fills one bank while M
        // consumes the other.
        SetFlag<HardEvent::M_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::M_MTE2>(EVENT_ID3);

#if defined(GMM_STAGE_PROFILE)
        profileSetupCycles =
            ReadGmmProfileCounter() - profileStageStart;
#endif

        int64_t passedTokenNum = 0;
#if defined(GMM_CROSS_TILE_X_PREFETCH)
        bool crossTileXPrefetched = false;
#endif
#if defined(GMM_CROSS_TILE_B2_Q0_PRELOAD)
        uint32_t crossTileB2PreloadedPasses = 0U;
#endif
#if defined(GMM_CROSS_TILE_SCALE_Q01_PRELOAD)
        bool crossTileScalePairPreloaded = false;
#endif
        for (uint32_t groupIdx = 0; groupIdx < groupNum_; groupIdx++)
        {
            int64_t expertTokenNum = static_cast<int64_t>(groupTokensGm.GetValue(groupIdx));
            if (expertTokenNum <= 0)
                continue;

            int64_t iterTimes =
                (expertTokenNum + maxOneTurnToken - 1) / maxOneTurnToken;
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
            profileEdgeDistinctActiveExperts_++;
            if (iterTimes > 1)
            {
                profileEdgeMultiTileExperts_++;
                profileEdgeRedundantTileWeightReads_ +=
                    static_cast<uint64_t>(iterTimes - 1);
            }
#endif
            int64_t tailTokenNum =
                expertTokenNum - maxOneTurnToken * (iterTimes - 1);
            for (int64_t iter = 0; iter < iterTimes; iter++)
            {
                int64_t curTokenNum = (iter < iterTimes - 1) ? maxOneTurnToken : tailTokenNum;
                int64_t curTokenAligned = ((curTokenNum + ROWS_FOR_MMAD_MSD - 1) /
                                           ROWS_FOR_MMAD_MSD) *
                                          ROWS_FOR_MMAD_MSD;

#if defined(GMM_STAGE_PROFILE)
                profileIterationCount++;
                profilePhaseXSliceCount++;
                profileTokenCount += static_cast<uint64_t>(curTokenNum);
                profileStageStart = ReadGmmProfileCounter();
#endif
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
                profileEdgeLogicalRows_ +=
                    static_cast<uint64_t>(curTokenNum);
                profileEdgePhysicalRows_ +=
                    static_cast<uint64_t>(curTokenAligned);
                uint32_t profileEdgeCurrentMBin = ProfileEdgeMBin(
                    static_cast<uint32_t>(curTokenNum));
                profileEdgeTileCountByM_[profileEdgeCurrentMBin]++;
#if defined(GMM_STAGE_PROFILE_FIXPIPE_BY_M)
                profileEdgeCurrentMBin_ = profileEdgeCurrentMBin;
#endif
#endif
#if defined(GMM_STAGE_TRACE_ONE_TILE)
#if defined(GMM_STAGE_TRACE_FIRST_ACTIVE)
                traceTileActive_ = !traceTileCaptured_ &&
                    traceActiveTileOrdinal_ ==
                        static_cast<uint32_t>(
                            GMM_STAGE_TRACE_ACTIVE_ORDINAL);
                traceActiveTileOrdinal_++;
#else
                traceTileActive_ =
                    groupIdx ==
                        static_cast<uint32_t>(GMM_STAGE_TRACE_GROUP) &&
                    iter == static_cast<int64_t>(GMM_STAGE_TRACE_ITER);
#endif
                if (traceTileActive_)
                {
#if defined(GMM_STAGE_TRACE_FIRST_ACTIVE)
                    traceTileCaptured_ = true;
#endif
                    traceOriginTs_ = ReadGmmProfileCounter();
                    WriteTraceValue(2U,
                        (static_cast<uint64_t>(curTokenNum) << 32U) |
                        (static_cast<uint64_t>(iter) << 16U) |
                        static_cast<uint64_t>(groupIdx));
                }
#endif

                int64_t tokenGmOffset =
                    passedTokenNum + iter * maxOneTurnToken;
                uint64_t xBaseOffset = static_cast<uint64_t>(tokenGmOffset) * xCol_;

                // Consume the previous iteration's raw-tile release.  Phase X
                // itself is protected by V_MTE2(ID0).  Publish the selected
                // raw-UB ownership event after its last vector instruction.
                WaitFlag<HardEvent::V_M>(EVENT_ID1);

                // The UB arena must be producer-owned before Phase X. The
                // final scalar loop reads per-token scales directly from GM,
                // so there is no corresponding persistent UB DMA.
#if defined(GMM_CROSS_TILE_X_PREFETCH)
                if (!crossTileXPrefetched)
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
#else
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
#endif

                uint32_t mAligned32 =
                    static_cast<uint32_t>(curTokenAligned);
                LocalTensor<int8_t> xHighL1 = xHighL1_.Get<int8_t>();
#if !defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL)
                LocalTensor<int8_t> xLowL1 = xLowL1_.Get<int8_t>();
#endif
                uint16_t m = static_cast<uint16_t>(curTokenAligned);
                uint16_t k4 = static_cast<uint16_t>(kPerPass_);

                // L0A holds resident H/L planes and one K256 all-4
                // correction image.
                LocalTensor<int4b_t> l0aBase = l0aBuf_.Get<int4b_t>();
                uint32_t l0aRegionElems = mAligned32 * kPerPass_;
                LocalTensor<int4b_t> l0aHigh = l0aBase;
                uint32_t residentL0APlaneElems =
                    mAligned32 * xCol_;
                LocalTensor<int4b_t> l0aLow =
                    l0aBase[residentL0APlaneElems];
                LocalTensor<int4b_t> l0aOnes =
                    l0aBase[residentL0APlaneElems * 2U];

                // Direct B2 divides the 64-KiB allocation into two 32-KiB
                // ping/pong banks. A bank is either K128*N512/2 or
                // K64*N1024/2 packed bytes.
                LocalTensor<int4b_t> l0bWeight = l0bBuf_.Get<int4b_t>();
                constexpr uint32_t directB2BankElems =
                    128U * 512U;
                LocalTensor<int4b_t> l0bDirectPing = l0bWeight;
                LocalTensor<int4b_t> l0bDirectPong =
                    l0bWeight[directB2BankElems];

#if defined(GMM_CROSS_TILE_B2_Q0_PRELOAD)
                // Only the first channel of the successor tile consumes this
                // state. Its pass loop still owns and returns the normal B2
                // ping/pong events.
                uint32_t directInitialPreloadedPasses =
                    crossTileB2PreloadedPasses;
                crossTileB2PreloadedPasses = 0U;
#endif
#if defined(GMM_CROSS_TILE_SCALE_Q01_PRELOAD)
                // The carried pair belongs to cb0/q0-q1 only. It is cleared
                // after q0 consumes and compacts both packed slots.
                bool initialScalePairPreloaded =
                    crossTileScalePairPreloaded;
                crossTileScalePairPreloaded = false;
#endif

#if defined(GMM_WEIGHT_DIRECT_B2_K128_CROSS_CHANNEL_LOOKAHEAD) || \
    defined(GMM_WEIGHT_DIRECT_B2_K128_CROSS_CHANNEL_POST_CUBE_ISSUE) || \
    defined(GMM_FLOOR_FULL_CURRENT_LAYOUT_PHASEX_B2_PASS0_LOOKAHEAD)
                // Cross-channel probes fill this later in the channel loop.
                // Mode 18 fills it once here, beneath Phase X, and q0/cb0
                // consumes the already-published MTE2_M(ID2) edge.
                bool directPass0Preloaded = false;
#endif

                // L0C component regions.
                uint32_t l0cRegionSize = mAligned32 * maxWeightColOneTurn;
                LocalTensor<int32_t> l0cLT = l0cBuf_.Get<int32_t>();
                LocalTensor<int32_t> l0cHigh = l0cLT;
                LocalTensor<int32_t> l0cLow = l0cLT[l0cRegionSize];
                // The correction is folded into l0cLow; no third L0C plane
                // exists in the exact two-plane N1024 allocation.
                LocalTensor<int32_t> l0cWColSum = l0cLT;

                // === Phase X: decompose X into x_high/x_low int4b_t in L1 ===
                // K_ch<=512 uses one pass; larger channels use 512-wide
                // slices while retaining one full-K Mmad per channel.
                uint32_t l1ChSize = mAligned32 * (kPerPass_ / 2); // full K per ch in L1
                uint32_t kSlicesPerChannel =
                    (kPerPass_ + phaseXK_ - 1U) / phaseXK_;
                uint32_t totalPhases =
                    channelNum_ * kSlicesPerChannel;

                // Load the complete source image once. Paired producers read
                // adjacent K256 groups and the Q3 tail producer handles its
                // final unpaired K256 group without crossing a source row.
#if defined(GMM_CROSS_TILE_X_PREFETCH)
                if (!crossTileXPrefetched)
                {
#endif
                    DataCopy(transLT_, xGm[xBaseOffset],
                             {static_cast<uint16_t>(curTokenNum),
                              static_cast<uint16_t>(
                                  xCol_ / INT8_PER_BLOCK_MSD),
                              0, 0});
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
#if defined(GMM_CROSS_TILE_X_PREFETCH)
                }
                crossTileXPrefetched = false;
#endif
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);

#if defined(GMM_FLOOR_FULL_CURRENT_LAYOUT_PHASEX_B2_PASS0_LOOKAHEAD)
                // Isolate the tile-bootstrap opportunity: issue only the
                // first physical pass of cb0/q0 after X reaches UB, leaving
                // the remaining passes at their production sites. B2 ping
                // does not alias the Phase-X UB, L1 or L0A resources.
                uint32_t firstLookaheadColCount =
                    totalColBatch > 1U
                        ? static_cast<uint32_t>(maxWeightColOneTurn)
                        : weightCol_;
                WaitFlag<HardEvent::M_MTE2>(EVENT_ID2);
                if (firstLookaheadColCount == 1024U)
                {
                    LoadWeightDirectK64ToL0B(
                        0U, 0U, static_cast<uint32_t>(groupIdx), 0U,
                        firstLookaheadColCount, l0bDirectPing);
                }
                else
                {
                    LoadWeightDirectToL0B(
                        0U, 0U, static_cast<uint32_t>(groupIdx), 0U,
                        firstLookaheadColCount, l0bDirectPing);
                }
                SetFlag<HardEvent::MTE2_M>(EVENT_ID2);
                directPass0Preloaded = true;
#endif

#if defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL)
                uint32_t packedQ8RowStride = xCol_;
#else
                uint32_t packedQ8RowStride = xCol_ / 2U;
#endif
                uint32_t pairedChannels = channelNum_ & ~1U;
                for (uint32_t firstChannel = 0U;
                     firstChannel < pairedChannels; firstChannel += 2U)
                {
                    uint32_t sourceQOffset =
                        firstChannel * kPerPass_;
                    uint32_t packedQOffset = sourceQOffset / 2U;
#if defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL)
                    // Keep the combined image behind one tensor/base pointer.
                    // Passing two aliased LocalTensor views through the
                    // independent-plane helper is not a supported compiler
                    // aliasing contract on all device builds.
                    DecomposeXInt8ThreePlanePairStackCombined(
                        transLT_[sourceQOffset],
                        static_cast<uint32_t>(curTokenNum),
                        trans2LT_, xCol_, packedQ8RowStride,
                        packedQOffset);
#else
                    DecomposeXInt8ThreePlanePairStack(
                        transLT_[sourceQOffset],
                        static_cast<uint32_t>(curTokenNum),
                        trans2LT_[packedQOffset],
                        trans3LT_[packedQOffset],
                        xCol_, packedQ8RowStride);
#endif
                }
                if (pairedChannels != channelNum_)
                {
                    uint32_t tailSourceOffset =
                        pairedChannels * kPerPass_;
                    uint32_t tailPackedOffset =
                        tailSourceOffset / 2U;
#if defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL)
                    DecomposeXInt8ThreePlaneSingleStack(
                        transLT_[tailSourceOffset],
                        static_cast<uint32_t>(curTokenNum),
                        trans2LT_[tailPackedOffset],
                        trans2LT_[xCol_ / 2U + tailPackedOffset],
                        xCol_, packedQ8RowStride);
#else
                    DecomposeXInt8ThreePlaneSingleStack(
                        transLT_[tailSourceOffset],
                        static_cast<uint32_t>(curTokenNum),
                        trans2LT_[tailPackedOffset],
                        trans3LT_[tailPackedOffset],
                        xCol_, packedQ8RowStride);
#endif
                }

                // Materialize the complete physical M16 image.  A padded
                // x=0 row uses low=+7 in the radix-7 representation.
                if (curTokenAligned > curTokenNum)
                {
#ifdef GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL
                    LocalTensor<int16_t> combined16 =
#else
                    LocalTensor<int16_t> high16 =
#endif
                        trans2LT_.ReinterpretCast<int16_t>();
#ifdef GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL
                    uint32_t packedI16PerPlaneRow = xCol_ / 4U;
                    uint32_t packedI16PerCombinedRow = xCol_ / 2U;
#else
                    LocalTensor<int16_t> low16 =
                        trans3LT_.ReinterpretCast<int16_t>();
                    uint32_t packedI16PerFullRow = xCol_ / 4U;
#endif
                    for (uint32_t row =
                             static_cast<uint32_t>(curTokenNum);
                         row < mAligned32; row++)
                    {
#ifdef GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL
                        uint32_t highOffset =
                            row * packedI16PerCombinedRow;
                        uint32_t lowOffset =
                            highOffset + packedI16PerPlaneRow;
#else
                        uint32_t rowOffset =
                            row * packedI16PerFullRow;
#endif
                        Duplicate<int16_t>(
#ifdef GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL
                            combined16[highOffset],
#else
                            high16[rowOffset],
#endif
                            static_cast<int16_t>(0),
#ifdef GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL
                            packedI16PerPlaneRow);
#else
                            packedI16PerFullRow);
#endif
                        Duplicate<int16_t>(
#ifdef GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL
                            combined16[lowOffset],
#else
                            low16[rowOffset],
#endif
                            PHASE_X_PACKED_PAD_MSD,
#ifdef GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL
                            packedI16PerPlaneRow);
#else
                            packedI16PerFullRow);
#endif
                    }
                    PipeBarrier<PIPE_V>();
                }

                // One contiguous source row now spans every Q channel. The
                // combined allocation can publish it as one 64-block command;
                // the default diagnostic keeps independent 32-block H/L
                // commands so command width can be validated separately.
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
#ifdef GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL
                // Isolate the 64-block MTE3 command while preserving the
                // combined physical allocation. H and L each use the exact
                // 32-block scatter geometry accepted by the separate-plane
                // control; L is simply based at the upper 16 KiB.
                uint32_t combinedPlaneBytes =
                    mAligned32 * xCol_ / 2U;
                DataCopyParams planeScatter = {
                    static_cast<uint16_t>(
                        xCol_ / 2U / INT8_PER_BLOCK_MSD),
                    1U, 0U,
                    static_cast<uint16_t>(
                        ROWS_FOR_MMAD_MSD - 1U)};
                for (uint32_t row = 0U;
                     row < mAligned32; row++)
                {
                    uint32_t sourceRowOffset = row * xCol_;
                    uint32_t destinationRowOffset =
                        row * INT8_PER_BLOCK_MSD;
                    DataCopy(
                        xHighL1[destinationRowOffset],
                        trans2LT_[sourceRowOffset],
                        planeScatter);
                    DataCopy(
                        xHighL1[combinedPlaneBytes +
                                  destinationRowOffset],
                        trans2LT_[sourceRowOffset + xCol_ / 2U],
                        planeScatter);
                }
#else
                CopyXToL1ZZ(
                    trans2LT_, xHighL1,
                    curTokenAligned, curTokenAligned,
                    0U, xCol_, xCol_);
                CopyXToL1ZZ(
                    trans3LT_, xLowL1,
                    curTokenAligned, curTokenAligned,
                    0U, xCol_, xCol_);
#endif
                SetFlag<HardEvent::MTE3_V>(EVENT_ID7);

                WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
                SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                // Consume the L0A ownership token left by initialization or
                // the previous M tile, then publish the complete resident
                // image before the first channel can address it.
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
#ifdef GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL
#ifdef GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL_ONE_MTE1
                LoadFullQ8CombinedToL0A(
                    xHighL1, mAligned32, l0aBase);
#else
                // Keep the combined physical layout while isolating the
                // 64-fractal MTE1 command as two proven 32-fractal loads.
                uint32_t combinedLowByteOffset =
                    mAligned32 * xCol_ / 2U;
                LoadFullQ8PlaneToL0A(
                    xHighL1, mAligned32, l0aBase);
                LoadFullQ8PlaneToL0A(
                    xHighL1[combinedLowByteOffset], mAligned32,
                    l0aBase[residentL0APlaneElems]);
#endif
#else
                LoadFullQ8PlaneToL0A(
                    xHighL1, mAligned32, l0aBase);
                LoadFullQ8PlaneToL0A(
                    xLowL1, mAligned32,
                    l0aBase[residentL0APlaneElems]);
#endif
                LoadXInt4ToL0A(
                    onesL1_.Get<int8_t>(), curTokenAligned,
                    l0aOnes);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                SetFlag<HardEvent::V_M>(EVENT_ID1); // Phase-X vector use of raw arena is done

#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
                profileEdgeXL1L0ABytes_ +=
                    static_cast<uint64_t>(mAligned32) * xCol_;
#if defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL) && \
    defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL_ONE_MTE1)
                profileEdgeXL1L0ACommands_ += 1ULL;
#else
                profileEdgeXL1L0ACommands_ += 2ULL;
#endif
#endif
#if defined(GMM_STAGE_PROFILE)
                profilePhaseXCycles +=
                    ReadGmmProfileCounter() - profileStageStart;
#endif

                // === ColBatch loop (pipelined channel work + CopyOut) ===
                for (uint32_t colBatchIdx = 0; colBatchIdx < totalColBatch; colBatchIdx++)
                {
#if defined(GMM_STAGE_PROFILE)
                    profileColBatchCount++;
                    uint64_t profileChannelBodyStart =
                        ReadGmmProfileCounter();
#endif
                    uint32_t curColCount =
                        (colBatchIdx + 1 < totalColBatch)
                            ? static_cast<uint32_t>(
                                  maxWeightColOneTurn)
                            : (weightCol_ -
                               colBatchIdx *
                                   static_cast<uint32_t>(
                                       maxWeightColOneTurn));

                    bool directWideK64 = curColCount == 1024U;
                    uint32_t directB2K =
                        directWideK64 ? 64U : 128U;
                    uint32_t directB2Passes =
                        directWideK64 ? 4U : 2U;
                    uint32_t directNStart =
                        colBatchIdx *
                        static_cast<uint32_t>(maxWeightColOneTurn);

                    // Double-buffer CopyOut: wait previous MTE3 to finish
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
                    uint64_t profileCopyoutReuseStart =
                        ReadGmmProfileCounter();
#endif
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
                    profileEdgeCopyoutReuseWait_ +=
                        ReadGmmProfileCounter() -
                        profileCopyoutReuseStart;
#endif
                    // Prime channel 0. Subsequent channels are loaded from
                    // inside the preceding channel while its Cube/V work runs.
#if defined(GMM_CROSS_TILE_SCALE_Q01_PRELOAD)
                    if (!(colBatchIdx == 0U &&
                          initialScalePairPreloaded))
                    {
#endif
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                    uint64_t firstScaleOff =
                        static_cast<uint64_t>(groupIdx) *
                            channelNum_ * weightCol_ +
                        colBatchIdx * maxWeightColOneTurn;
                    DataCopy<uint64_t>(
                        scaleInt64LT_,
                        scaleGm[firstScaleOff],
                        curColCount);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
                    ProfileEdgeScaleIssued(0U);
#endif
#if defined(GMM_STAGE_TRACE_ONE_TILE)
                    if (traceTileActive_)
                        TraceStamp(colBatchIdx * channelNum_, 4U);
#endif
#if defined(GMM_CROSS_TILE_SCALE_Q01_PRELOAD)
                    }
#endif

                    // wL1 ping/pong at L1 level for channel overlap:
                    // Even channels use wL1Ping_, odd channels use wL1Pong_
                    // MTE2 prefetches into the OTHER buffer while Cube+V process current

                    for (uint32_t curChannel = 0; curChannel < channelNum_; curChannel++)
                    {
#if defined(GMM_STAGE_PROFILE)
                        profileChannelCount++;
                        uint64_t profileWeightStart =
                            ReadGmmProfileCounter();
#endif
#if defined(GMM_STAGE_TRACE_ONE_TILE)
                        traceActiveRecord_ =
                            colBatchIdx * channelNum_ + curChannel;
                        TraceStamp(traceActiveRecord_, 0U);
#endif
                        uint32_t residentChannelOffset =
                            curChannel * l0aRegionElems;
                        l0aHigh =
                            l0aBase[residentChannelOffset];
                        l0aLow = l0aBase[
                            residentL0APlaneElems +
                            residentChannelOffset];
                        // === Matrix-side loads ===
#if defined(GMM_STAGE_TRACE_ONE_TILE)
                        TraceStamp(traceActiveRecord_, 1U);
#endif
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
                        uint64_t profileEdgeL0WaitStart =
                            ReadGmmProfileCounter();
#endif
                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);    // L0 free from prev Mmad
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
                        uint64_t profileEdgeL0Wait =
                            ReadGmmProfileCounter() -
                            profileEdgeL0WaitStart;
                        profileEdgeL0ReuseWaitSum_ +=
                            profileEdgeL0Wait;
                        if (profileEdgeL0Wait >
                            profileEdgeL0ReuseWaitMax_)
                            profileEdgeL0ReuseWaitMax_ =
                                profileEdgeL0Wait;
#endif
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);

                        // Start pass zero as soon as the ping B2 bank becomes
                        // producer-owned.  This MTE2 transfer overlaps the
                        // A-side MTE1 work queued immediately above.
#if defined(GMM_CROSS_TILE_B2_Q0_PRELOAD)
                        if (directInitialPreloadedPasses == 0U)
                        {
#elif defined(GMM_WEIGHT_DIRECT_B2_K128_CROSS_CHANNEL_LOOKAHEAD) || \
    defined(GMM_WEIGHT_DIRECT_B2_K128_CROSS_CHANNEL_POST_CUBE_ISSUE) || \
    defined(GMM_FLOOR_FULL_CURRENT_LAYOUT_PHASEX_B2_PASS0_LOOKAHEAD)
                        if (directPass0Preloaded)
                        {
                            // The preceding channel already published the
                            // MTE2_M(ID2) event for this pass. Its consumer
                            // below deliberately retains ownership ordering.
                            directPass0Preloaded = false;
                        }
                        else
                        {
#endif
                        WaitFlag<HardEvent::M_MTE2>(EVENT_ID2);
                        if (directWideK64)
                        {
                            LoadWeightDirectK64ToL0B(
                                curChannel, directNStart,
                                static_cast<uint32_t>(groupIdx), 0U,
                                curColCount, l0bDirectPing);
                        }
                        else
                        {
                            LoadWeightDirectToL0B(
                                curChannel, colBatchIdx,
                                static_cast<uint32_t>(groupIdx), 0U,
                                curColCount, l0bDirectPing);
                        }
                        SetFlag<HardEvent::MTE2_M>(EVENT_ID2);
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
                        ProfileEdgeWeightIssued(
                            static_cast<uint64_t>(directB2K) *
                                curColCount / 2U,
                            directWideK64
                                ? 1U
                                : DirectB2K128LoadCommandCount(
                                      curColCount));
#endif
#if defined(GMM_CROSS_TILE_B2_Q0_PRELOAD) || \
    defined(GMM_WEIGHT_DIRECT_B2_K128_CROSS_CHANNEL_LOOKAHEAD) || \
    defined(GMM_WEIGHT_DIRECT_B2_K128_CROSS_CHANNEL_POST_CUBE_ISSUE) || \
    defined(GMM_FLOOR_FULL_CURRENT_LAYOUT_PHASEX_B2_PASS0_LOOKAHEAD)
                        }
#endif
#if defined(GMM_STAGE_TRACE_ONE_TILE)
                        TraceStamp(traceActiveRecord_, 3U);
#endif

                        // === MTE2: scale load ‖ prefetch next-ch weight ===
                        bool scalePairLeader =
                            (curChannel & 1U) == 0U;
                        if (scalePairLeader)
                        {
                            // Even q is always resident in the packed ping
                            // slot. If q+1 exists, load it into packed pong and
                            // compact both destinations. The default publishes
                            // one V_S edge; the FP16 no-V_S schedule keeps the
                            // producer and consumer on the legacy V pipe.
#if defined(GMM_STAGE_TRACE_ONE_TILE)
                            TraceStamp(traceActiveRecord_, 9U);
#endif
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
                            ProfileEdgeScaleReady(0U);
#else
                            WaitFlag<HardEvent::MTE2_V>(
                                EVENT_ID4);
#endif
                            bool hasScalePair =
                                curChannel + 1U < channelNum_;
                            if (hasScalePair)
                            {
#if defined(GMM_CROSS_TILE_SCALE_Q01_PRELOAD)
                                if (!(colBatchIdx == 0U &&
                                      curChannel == 0U &&
                                      initialScalePairPreloaded))
                                {
#endif
                                WaitFlag<HardEvent::V_MTE2>(
                                    EVENT_ID5);
                                uint64_t oddScaleOff =
                                    (static_cast<uint64_t>(
                                         groupIdx) *
                                         channelNum_ +
                                     curChannel + 1U) *
                                        weightCol_ +
                                    colBatchIdx *
                                        maxWeightColOneTurn;
                                DataCopy<uint64_t>(
                                    scaleInt64PongLT_,
                                    scaleGm[oddScaleOff],
                                    curColCount);
                                SetFlag<HardEvent::MTE2_V>(
                                    EVENT_ID6);
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
                                ProfileEdgeScaleIssued(1U);
#endif
#if defined(GMM_STAGE_TRACE_ONE_TILE)
                                if (TraceRecordEnabled(
                                        traceActiveRecord_ + 1U))
                                    TraceStamp(
                                        traceActiveRecord_ + 1U, 4U);
                                TraceStamp(traceActiveRecord_, 5U);
#endif
#if defined(GMM_CROSS_TILE_SCALE_Q01_PRELOAD)
                                }
#endif
                                // The entire producer and its later FP16
                                // Cast consumer use legacy V instructions.
                                // Queue the odd packed-scale dependency
                                // between the two compactions so V program
                                // order replaces the old V-to-scalar drain.
                                CompactScalePairReduceFp32To(
                                    curColCount,
                                    scaleInt64LT_,
                                    scaleFp32LT_);
#if defined(GMM_SCALE_COMPACT_EARLY_FP16)
                                Cast(
                                    scaleFp16LT_, scaleFp32LT_,
                                    RoundMode::CAST_NONE,
                                    curColCount);
                                PipeBarrier<PIPE_V>();
#endif
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
                                ProfileEdgeScaleReady(1U);
#else
                                WaitFlag<HardEvent::MTE2_V>(
                                    EVENT_ID6);
#endif
                                CompactScalePairReduceFp32To(
                                    curColCount,
                                    scaleInt64PongLT_,
                                    scaleFp32PongLT_);
#if defined(GMM_SCALE_COMPACT_EARLY_FP16)
                                Cast(
                                    scaleFp16PongLT_,
                                    scaleFp32PongLT_,
                                    RoundMode::CAST_NONE,
                                    curColCount);
                                PipeBarrier<PIPE_V>();
#endif
#if defined(GMM_STAGE_TRACE_ONE_TILE)
                                TraceStamp(traceActiveRecord_, 6U);
                                if (TraceRecordEnabled(
                                        traceActiveRecord_ + 1U))
                                    TraceStamp(
                                        traceActiveRecord_ + 1U, 6U);
#endif
                                SetFlag<HardEvent::V_MTE2>(
                                    EVENT_ID5);
#if defined(GMM_CROSS_TILE_SCALE_Q01_PRELOAD)
                                if (colBatchIdx == 0U &&
                                    curChannel == 0U)
                                    initialScalePairPreloaded = false;
#endif
                            }
                            else
                            {
                                CompactScalePairReduceFp32To(
                                    curColCount,
                                    scaleInt64LT_,
                                    scaleFp32LT_);
#if defined(GMM_SCALE_COMPACT_EARLY_FP16)
                                Cast(
                                    scaleFp16LT_, scaleFp32LT_,
                                    RoundMode::CAST_NONE,
                                    curColCount);
                                PipeBarrier<PIPE_V>();
#endif
                            }
                            SetFlag<HardEvent::V_MTE2>(
                                EVENT_ID2);
                            activeScaleFp32LT_ =
                                scaleFp32LT_;
#if defined(GMM_SCALE_COMPACT_EARLY_FP16)
                            activeScaleFp16LT_ = scaleFp16LT_;
#endif
                        }
                        else
                        {
                            // The preceding even channel already compacted
                            // and published this odd channel's scales. Use its
                            // second compact slot and prepare q+1 in packed
                            // ping for the next pair.
                            activeScaleFp32LT_ =
                                scaleFp32PongLT_;
#if defined(GMM_SCALE_COMPACT_EARLY_FP16)
                            activeScaleFp16LT_ = scaleFp16PongLT_;
#endif
                            if (curChannel + 1U < channelNum_)
                            {
                                WaitFlag<HardEvent::V_MTE2>(
                                    EVENT_ID2);
                                uint64_t nextEvenScaleOff =
                                    (static_cast<uint64_t>(
                                         groupIdx) *
                                         channelNum_ +
                                     curChannel + 1U) *
                                        weightCol_ +
                                    colBatchIdx *
                                        maxWeightColOneTurn;
                                DataCopy<uint64_t>(
                                    scaleInt64LT_,
                                    scaleGm[nextEvenScaleOff],
                                    curColCount);
                                SetFlag<HardEvent::MTE2_V>(
                                    EVENT_ID4);
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
                                ProfileEdgeScaleIssued(0U);
#endif
#if defined(GMM_STAGE_TRACE_ONE_TILE)
                                if (TraceRecordEnabled(
                                        traceActiveRecord_ + 1U))
                                    TraceStamp(
                                        traceActiveRecord_ + 1U, 4U);
#endif
                            }
                        }

#if defined(GMM_STAGE_PROFILE)
                        profileWeightL0Cycles +=
                            ReadGmmProfileCounter() - profileWeightStart;
                        uint64_t profileCubeStart =
                            ReadGmmProfileCounter();
#endif


                        // === Cube: C_high=x_high*W, C_low=x_low*W,
                        // plus the wColSum correction plane. ===
                        // Full K_ch per pass, curColCount for partial last CB
                        uint16_t nCur = static_cast<uint16_t>(curColCount);
                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0); // L0A/L0B loaded
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
                        uint64_t profileEdgeL0cWaitStart =
                            ReadGmmProfileCounter();
#endif
                        WaitFlag<HardEvent::FIX_M>(EVENT_ID0); // previous Fixpipe released L0C
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
                        uint64_t profileEdgeL0cWait =
                            ReadGmmProfileCounter() -
                            profileEdgeL0cWaitStart;
                        profileEdgeL0cReuseWaitSum_ +=
                            profileEdgeL0cWait;
                        if (profileEdgeL0cWait >
                            profileEdgeL0cReuseWaitMax_)
                            profileEdgeL0cReuseWaitMax_ =
                                profileEdgeL0cWait;
#endif
#if defined(GMM_STAGE_TRACE_ONE_TILE)
                        TraceStamp(traceActiveRecord_, 7U);
#endif

                        // Reconstruct the same K256 dot products in two K128
                        // passes. While M consumes bank p, MTE2 fills bank
                        // p+1. Each pass also accumulates two all-4 correction
                        // products into low, preserving +8*sum(W).
#if defined(GMM_WEIGHT_DIRECT_B2_K128_CROSS_CHANNEL_LOOKAHEAD) || \
    defined(GMM_WEIGHT_DIRECT_B2_K128_CROSS_CHANNEL_POST_CUBE_ISSUE)
                        bool directK128HasSuccessor =
                            curChannel + 1U < channelNum_ ||
                            colBatchIdx + 1U < totalColBatch;
                        uint32_t directK128NextChannel =
                            curChannel + 1U < channelNum_
                                ? curChannel + 1U : 0U;
                        uint32_t directK128NextColBatch =
                            curChannel + 1U < channelNum_
                                ? colBatchIdx : colBatchIdx + 1U;
                        uint32_t directK128NextColCount = curColCount;
                        if (curChannel + 1U == channelNum_ &&
                            directK128HasSuccessor)
                        {
                            directK128NextColCount =
                                directK128NextColBatch + 1U < totalColBatch
                                    ? static_cast<uint32_t>(
                                          maxWeightColOneTurn)
                                    : weightCol_ -
                                          directK128NextColBatch *
                                              static_cast<uint32_t>(
                                                  maxWeightColOneTurn);
                        }
#endif
                        for (uint32_t directPass = 0U;
                             directPass < directB2Passes; directPass++)
                        {
                            bool directPing =
                                (directPass & 1U) == 0U;
                            LocalTensor<int4b_t> directWeight =
                                directPing
                                    ? l0bDirectPing
                                    : l0bDirectPong;
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
                            if (directPing)
                                ProfileEdgeWeightReady(
                                    curChannel, EVENT_ID2);
                            else
                                ProfileEdgeWeightReady(
                                    curChannel, EVENT_ID3);
#else
                            if (directPing)
                                WaitFlag<HardEvent::MTE2_M>(EVENT_ID2);
                            else
                                WaitFlag<HardEvent::MTE2_M>(EVENT_ID3);
#endif
#if defined(GMM_STAGE_TRACE_ONE_TILE)
                            if (directPass == 0U)
                                TraceStamp(traceActiveRecord_, 2U);
#endif

                            if (directPass + 1U < directB2Passes
#if defined(GMM_CROSS_TILE_B2_Q0_PRELOAD)
                                && directPass + 1U >=
                                    directInitialPreloadedPasses
#endif
                               )
                            {
                                bool nextDirectPing =
                                    ((directPass + 1U) & 1U) == 0U;
                                LocalTensor<int4b_t> nextDirectWeight =
                                    nextDirectPing
                                        ? l0bDirectPing
                                        : l0bDirectPong;
                                if (nextDirectPing)
                                    WaitFlag<HardEvent::M_MTE2>(EVENT_ID2);
                                else
                                    WaitFlag<HardEvent::M_MTE2>(EVENT_ID3);
                                if (directWideK64)
                                {
                                    LoadWeightDirectK64ToL0B(
                                        curChannel, directNStart,
                                        static_cast<uint32_t>(groupIdx),
                                        directPass + 1U, curColCount,
                                        nextDirectWeight);
                                }
                                else
                                {
                                    LoadWeightDirectToL0B(
                                        curChannel, colBatchIdx,
                                        static_cast<uint32_t>(groupIdx),
                                        directPass + 1U, curColCount,
                                        nextDirectWeight);
                                }
                                if (nextDirectPing)
                                    SetFlag<HardEvent::MTE2_M>(EVENT_ID2);
                                else
                                    SetFlag<HardEvent::MTE2_M>(EVENT_ID3);
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
                                ProfileEdgeWeightIssued(
                                    static_cast<uint64_t>(directB2K) *
                                        curColCount / 2U,
                                    directWideK64
                                        ? 1U
                                        : DirectB2K128LoadCommandCount(
                                              curColCount));
#endif
                            }

#if defined(GMM_WEIGHT_DIRECT_B2_K128_CROSS_CHANNEL_LOOKAHEAD)
                            // Pass 0 has returned ping ownership. Start the
                            // successor's pass 0 while Cube consumes the
                            // current pass 1 from pong; the successor will
                            // consume its pending MTE2_M(ID2) event directly.
                            if (directPass + 1U == directB2Passes &&
                                directK128HasSuccessor)
                            {
                                WaitFlag<HardEvent::M_MTE2>(EVENT_ID2);
                                LoadWeightDirectToL0B(
                                    directK128NextChannel,
                                    directK128NextColBatch,
                                    static_cast<uint32_t>(groupIdx), 0U,
                                    directK128NextColCount,
                                    l0bDirectPing);
                                SetFlag<HardEvent::MTE2_M>(EVENT_ID2);
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
                                ProfileEdgeWeightIssued(
                                    static_cast<uint64_t>(directB2K) *
                                        directK128NextColCount / 2U,
                                    DirectB2K128LoadCommandCount(
                                        directK128NextColCount));
#endif
                                directPass0Preloaded = true;
                            }
#endif

                            uint32_t directAOffset =
                                directPass * mAligned32 * directB2K;
                            LocalTensor<int4b_t> directHigh =
                                l0aHigh[directAOffset];
                            LocalTensor<int4b_t> directLow =
                                l0aLow[directAOffset];
                            LocalTensor<int4b_t> directOnes =
                                l0aOnes[directAOffset];
                            bool firstDirectPass = directPass == 0U;
                            mad_s4(
                                (__cc__ int *)l0cHigh.GetPhyAddr(),
                                reinterpret_cast<__ca__ void *>(
                                    directHigh.GetPhyAddr()),
                                reinterpret_cast<__cb__ void *>(
                                    directWeight.GetPhyAddr()),
                                m, static_cast<uint16_t>(directB2K),
                                nCur, 0, false,
                                firstDirectPass, firstDirectPass);
#if defined(GMM_EARLY_HIGH_FIXPIPE_OVERLAP)
                            bool finalDirectPass =
                                directPass + 1U == directB2Passes;
                            if (finalDirectPass)
                            {
                                // This edge is queued on M immediately after
                                // the last high contribution. The following
                                // low/correction commands remain on M while
                                // FIX consumes the now-complete high image.
                                SetFlag<HardEvent::M_FIX>(EVENT_ID2);
                            }
#endif
                            mad_s4(
                                (__cc__ int *)l0cLow.GetPhyAddr(),
                                reinterpret_cast<__ca__ void *>(
                                    directLow.GetPhyAddr()),
                                reinterpret_cast<__cb__ void *>(
                                    directWeight.GetPhyAddr()),
                                m, static_cast<uint16_t>(directB2K),
                                nCur, 0, false,
                                firstDirectPass, firstDirectPass);
                            mad_s4(
                                (__cc__ int *)l0cLow.GetPhyAddr(),
                                reinterpret_cast<__ca__ void *>(
                                    directOnes.GetPhyAddr()),
                                reinterpret_cast<__cb__ void *>(
                                    directWeight.GetPhyAddr()),
                                m, static_cast<uint16_t>(directB2K),
                                nCur, 0, false, false, false);
#if defined(GMM_EARLY_HIGH_FIXPIPE_OVERLAP)
                            if (finalDirectPass)
                            {
                                StartHighFixpipeEarly(
                                    static_cast<uint32_t>(curTokenNum),
                                    static_cast<uint32_t>(curTokenAligned),
                                    curColCount, l0cHigh);
                            }
#endif
#if defined(GMM_WEIGHT_DIRECT_B2_K128_CROSS_CHANNEL_POST_CUBE_ISSUE)
                            // Queue the current pass-1 Cube work first. The
                            // successor transfer then occupies MTE2 while
                            // Cube executes, rather than delaying MMAD issue.
                            if (directPass + 1U == directB2Passes &&
                                directK128HasSuccessor)
                            {
                                WaitFlag<HardEvent::M_MTE2>(EVENT_ID2);
                                LoadWeightDirectToL0B(
                                    directK128NextChannel,
                                    directK128NextColBatch,
                                    static_cast<uint32_t>(groupIdx), 0U,
                                    directK128NextColCount,
                                    l0bDirectPing);
                                SetFlag<HardEvent::MTE2_M>(EVENT_ID2);
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
                                ProfileEdgeWeightIssued(
                                    static_cast<uint64_t>(directB2K) *
                                        directK128NextColCount / 2U,
                                    DirectB2K128LoadCommandCount(
                                        directK128NextColCount));
#endif
                                directPass0Preloaded = true;
                            }
#endif
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
                            profileEdgeMmadCommands_ +=
                                CUBE_COMPONENTS_PER_PASS_MSD;
                            uint64_t logicalPassMacs =
                                static_cast<uint64_t>(curTokenNum) *
                                directB2K * curColCount *
                                CUBE_COMPONENTS_PER_PASS_MSD;
                            uint64_t physicalPassMacs =
                                static_cast<uint64_t>(m) *
                                directB2K * curColCount *
                                CUBE_COMPONENTS_PER_PASS_MSD;
                            profileEdgeLogicalCubeMacs_ +=
                                logicalPassMacs;
                            profileEdgePhysicalCubeMacs_ +=
                                physicalPassMacs;
#endif

                            if (directPing)
                                SetFlag<HardEvent::M_MTE2>(EVENT_ID2);
                            else
                                SetFlag<HardEvent::M_MTE2>(EVENT_ID3);
                        }
#if defined(GMM_CROSS_TILE_B2_Q0_PRELOAD)
                        // No later channel or column batch may inherit q0's
                        // cross-tile bootstrap state.
                        directInitialPreloadedPasses = 0U;
#endif
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID0); // L0 free for next ch load
                        SetFlag<HardEvent::M_FIX>(EVENT_ID3); // completed L0C tile

                        // === Dequant: radix-7 subtracts the corrected low
                        // image because (low-7)*W == -r*W. ===
                        // Overlaps with MTE2 next-channel weight prefetch
                        WaitFlag<HardEvent::M_FIX>(EVENT_ID3); // Mmad done
#if defined(GMM_STAGE_TRACE_ONE_TILE)
                        TraceStamp(traceActiveRecord_, 8U);
                        TraceStamp(traceActiveRecord_, 10U);
#endif
#if defined(GMM_STAGE_PROFILE)
                        profileCubeCycles +=
                            ReadGmmProfileCounter() - profileCubeStart;
                        uint64_t profileDequantStart =
                            ReadGmmProfileCounter();
#endif

                        DequantAndAccumulateScalarFp16(
                            static_cast<uint32_t>(curTokenNum),
                            static_cast<uint32_t>(curTokenAligned),
                            curColCount, curChannel == 0U,
                            curChannel + 1U == channelNum_,
                            tokenGmOffset,
                            l0cHigh, l0cLow);
#if defined(GMM_STAGE_TRACE_ONE_TILE)
                        TraceStamp(traceActiveRecord_, 13U);
                        TraceStamp(traceActiveRecord_, 14U);
#endif
#if defined(GMM_STAGE_PROFILE)
                        profileDequantCycles +=
                            ReadGmmProfileCounter() -
                            profileDequantStart;
#endif
                    } // channel

#if defined(GMM_STAGE_PROFILE)
                    uint64_t profileChannelBodyElapsed =
                        ReadGmmProfileCounter() - profileChannelBodyStart;
                    profileChannelBodyCycles += profileChannelBodyElapsed;
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
                    profileEdgeChannelCyclesByM_[
                        profileEdgeCurrentMBin] +=
                        profileChannelBodyElapsed;
#endif
                    uint64_t profilePostprocessStart =
                        ReadGmmProfileCounter();
#endif


                    // The final channel already applied per-token scaling
                    // and copied the FP16 accumulator into this raw arena.
#if defined(GMM_CROSS_TILE_X_PREFETCH)
                    LocalTensor<half> copyOutBuf =
                        fp32OutputLT_.ReinterpretCast<half>();

                    // Only the final column batch ends the M tile. Find its
                    // immediate successor in logical token order, return the
                    // aliased arena to MTE2, and queue that X read before the
                    // current MTE3 output.  Zero-token experts do not change
                    // the token offset and are skipped.
                    if (colBatchIdx + 1U == totalColBatch)
                    {
                        bool hasNextTile = false;
                        int64_t nextTokenOffset = 0;
                        uint32_t nextTokenRows = 0U;
                        uint32_t nextGroupIndex = groupIdx;
                        if (iter + 1 < iterTimes)
                        {
                            hasNextTile = true;
                            nextTokenOffset =
                                tokenGmOffset + maxOneTurnToken;
                            nextTokenRows = static_cast<uint32_t>(
                                iter + 2 < iterTimes
                                    ? maxOneTurnToken : tailTokenNum);
                        }
                        else
                        {
                            nextTokenOffset =
                                passedTokenNum + expertTokenNum;
                            for (uint32_t nextGroup = groupIdx + 1U;
                                 nextGroup < groupNum_; nextGroup++)
                            {
                                int64_t nextExpertTokens =
                                    static_cast<int64_t>(
                                        groupTokensGm.GetValue(nextGroup));
                                if (nextExpertTokens > 0)
                                {
                                    hasNextTile = true;
                                    nextGroupIndex = nextGroup;
                                    nextTokenRows = static_cast<uint32_t>(
                                        nextExpertTokens < maxOneTurnToken
                                            ? nextExpertTokens
                                            : maxOneTurnToken);
                                    break;
                                }
                            }
                        }
                        if (hasNextTile)
                        {
                            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                            DataCopy(
                                transLT_,
                                xGm[static_cast<uint64_t>(
                                    nextTokenOffset) * xCol_],
                                {static_cast<uint16_t>(nextTokenRows),
                                 static_cast<uint16_t>(
                                     xCol_ / INT8_PER_BLOCK_MSD),
                                 0, 0});
                            SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
                            crossTileXPrefetched = true;

#if defined(GMM_CROSS_TILE_B2_Q0_PRELOAD)
                            // Preload only q0 pass0/pass1. For N1024 these
                            // are K64 images; an N512 residual uses the proven
                            // K128 loader. The successor pass loop consumes
                            // both ready edges, then resumes pass2/pass3 issue.
                            uint32_t nextFirstColCount =
                                totalColBatch > 1U
                                    ? static_cast<uint32_t>(
                                          maxWeightColOneTurn)
                                    : weightCol_;
                            bool nextWideK64 =
                                nextFirstColCount == 1024U;
                            WaitFlag<HardEvent::M_MTE2>(EVENT_ID2);
                            if (nextWideK64)
                            {
                                LoadWeightDirectK64ToL0B(
                                    0U, 0U, nextGroupIndex, 0U,
                                    nextFirstColCount, l0bDirectPing);
                            }
                            else
                            {
                                LoadWeightDirectToL0B(
                                    0U, 0U, nextGroupIndex, 0U,
                                    nextFirstColCount, l0bDirectPing);
                            }
                            SetFlag<HardEvent::MTE2_M>(EVENT_ID2);
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
                            ProfileEdgeWeightIssued(
                                static_cast<uint64_t>(
                                    nextWideK64 ? 64U : 128U) *
                                    nextFirstColCount / 2U,
                                nextWideK64
                                    ? 1U
                                    : DirectB2K128LoadCommandCount(
                                          nextFirstColCount));
#endif

                            WaitFlag<HardEvent::M_MTE2>(EVENT_ID3);
                            if (nextWideK64)
                            {
                                LoadWeightDirectK64ToL0B(
                                    0U, 0U, nextGroupIndex, 1U,
                                    nextFirstColCount, l0bDirectPong);
                            }
                            else
                            {
                                LoadWeightDirectToL0B(
                                    0U, 0U, nextGroupIndex, 1U,
                                    nextFirstColCount, l0bDirectPong);
                            }
                            SetFlag<HardEvent::MTE2_M>(EVENT_ID3);
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
                            ProfileEdgeWeightIssued(
                                static_cast<uint64_t>(
                                    nextWideK64 ? 64U : 128U) *
                                    nextFirstColCount / 2U,
                                nextWideK64
                                    ? 1U
                                    : DirectB2K128LoadCommandCount(
                                          nextFirstColCount));
#endif
                            crossTileB2PreloadedPasses = 2U;
#endif

#if defined(GMM_CROSS_TILE_SCALE_Q01_PRELOAD)
                            // Both packed-scale slots are producer-owned after
                            // the outgoing tile's final channel. Carry their
                            // normal ready edges into successor cb0/q0.
                            if (channelNum_ >= 2U)
                            {
                                uint32_t nextScaleColCount =
                                    totalColBatch > 1U
                                        ? static_cast<uint32_t>(
                                              maxWeightColOneTurn)
                                        : weightCol_;
                                uint64_t nextScaleBase =
                                    static_cast<uint64_t>(nextGroupIndex) *
                                    channelNum_ * weightCol_;
                                WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                                DataCopy<uint64_t>(
                                    scaleInt64LT_, scaleGm[nextScaleBase],
                                    nextScaleColCount);
                                SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
                                ProfileEdgeScaleIssued(0U);
#endif
                                WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
                                DataCopy<uint64_t>(
                                    scaleInt64PongLT_,
                                    scaleGm[
                                        nextScaleBase + weightCol_],
                                    nextScaleColCount);
                                SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
                                ProfileEdgeScaleIssued(1U);
#endif
                                crossTileScalePairPreloaded = true;
                            }
#endif
                        }
                    }
#else
                    LocalTensor<half> copyOutBuf =
                        tmpInt32LT_.ReinterpretCast<half>();
#endif

                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
#if defined(GMM_STAGE_PROFILE)
                    profilePostprocessCycles +=
                        ReadGmmProfileCounter() -
                        profilePostprocessStart;
                    uint64_t profileCopyOutStart =
                        ReadGmmProfileCounter();
#endif

                    // CopyOut: standard DataCopy UB->GM (ND format)
                    uint16_t blockCount =
                        static_cast<uint16_t>(curTokenNum);
                    uint16_t blockLen =
                        static_cast<uint16_t>(curColCount / 16);
                    uint16_t srcStride = 0;
                    uint16_t dstStride = static_cast<uint16_t>(
                        (weightCol_ - curColCount) / 16);
                    DataCopyParams copyOutParams = {blockCount, blockLen,
                                                    srcStride, dstStride};
#if defined(GMM_STAGE_TRACE_ONE_TILE)
                    uint64_t traceCopyEnd =
                        static_cast<uint64_t>(
                            tokenGmOffset + curTokenNum - 1) *
                            weightCol_ +
                        colBatchIdx * maxWeightColOneTurn + curColCount;
                    // The trace payload occupies the output tail. Suppress
                    // only transfers whose strided destination overlaps it.
                    if (traceCopyEnd <= traceOutputBase_)
                    {
#endif
                    DataCopy(yGm[tokenGmOffset * weightCol_ +
                                 colBatchIdx * maxWeightColOneTurn],
                             copyOutBuf, copyOutParams);
#if defined(GMM_STAGE_TRACE_ONE_TILE)
                    }
#endif
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
                    // Drain before the shared output/accumulation storage is
                    // reused by the next column batch.
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
#if defined(GMM_STAGE_PROFILE)
                    profileCopyOutCycles +=
                        ReadGmmProfileCounter() - profileCopyOutStart;
#endif
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
                } // colBatch
#if defined(GMM_CROSS_TILE_X_PREFETCH)
                if (!crossTileXPrefetched)
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
#else
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
#endif
            } // iter

            passedTokenNum += expertTokenNum;
        } // group

        // === DRAIN: consume outstanding events ===
#if defined(GMM_STAGE_PROFILE)
        uint64_t profileDrainStart = ReadGmmProfileCounter();
#endif
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
        WaitFlag<HardEvent::V_M>(EVENT_ID1);
        // A full channel pass returns both ping/pong banks to MTE2 ownership.
        // Consume both tokens before returning so repeated GroupedMatmul
        // invocations cannot inherit stale direct-B2 event state.
        WaitFlag<HardEvent::M_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::M_MTE2>(EVENT_ID3);
#if defined(GMM_STAGE_PROFILE)
        uint64_t profileEnd = ReadGmmProfileCounter();
        profileFinalDrainCycles += profileEnd - profileDrainStart;
        uint64_t profileTotalCycles =
            profileEnd - profileKernelStart_;
        uint64_t profileAttributedCycles =
            profileInitCycles_ + profileSetupCycles +
            profilePhaseXCycles + profileChannelBodyCycles +
            profilePostprocessCycles + profileCopyOutCycles +
            profileFinalDrainCycles;
        uint64_t profileUnattributedCycles =
            profileTotalCycles >= profileAttributedCycles
                ? profileTotalCycles - profileAttributedCycles
                : 0ULL;
        WriteStageProfile(
            profileTotalCycles, profileSetupCycles,
            profilePhaseXCycles, profileChannelBodyCycles,
            profileWeightL0Cycles, profileCubeCycles,
            profileDequantCycles, profilePostprocessCycles,
            profileCopyOutCycles, profileFinalDrainCycles,
            profileUnattributedCycles, profileClockReadCycles,
            profileIterationCount, profileColBatchCount,
            profileChannelCount, profilePhaseXSliceCount,
            profileTokenCount);
#endif

#if defined(GMM_FLOOR_FULL_CURRENT_LAYOUT_PIPELINE) || \
    defined(GMM_FLOOR_FULL_CURRENT_LAYOUT_PHASEX_B2_PASS0_LOOKAHEAD)
        // Keep all bookkeeping outside the timed interval.  The second scan
        // reads only the tiny group-list tensor and cannot perturb the exact
        // production schedule measured above.
        uint64_t fullCurrentLayoutElapsed =
            ReadGmmProfileCounter() - fullCurrentLayoutFloorStart;
        uint64_t floorTiles = 0ULL;
        uint64_t floorLogicalTokens = 0ULL;
        uint64_t floorAlignedRows = 0ULL;
        for (uint32_t floorGroup = 0U;
             floorGroup < groupNum_; floorGroup++)
        {
            int64_t floorExpertTokens = static_cast<int64_t>(
                groupTokensGm.GetValue(floorGroup));
            if (floorExpertTokens <= 0)
                continue;
            int64_t floorIterations =
                (floorExpertTokens + maxOneTurnToken - 1) /
                maxOneTurnToken;
            int64_t floorTailTokens = floorExpertTokens -
                maxOneTurnToken * (floorIterations - 1);
            floorLogicalTokens +=
                static_cast<uint64_t>(floorExpertTokens);
            floorTiles += static_cast<uint64_t>(floorIterations);
            if (floorIterations > 1)
            {
                floorAlignedRows +=
                    static_cast<uint64_t>(floorIterations - 1) *
                    AlignUp(static_cast<uint32_t>(maxOneTurnToken),
                            ROWS_FOR_MMAD_MSD);
            }
            floorAlignedRows += AlignUp(
                static_cast<uint32_t>(floorTailTokens),
                ROWS_FOR_MMAD_MSD);
        }

        uint64_t floorCommandsPerTile = 0ULL;
        for (uint32_t floorCb = 0U;
             floorCb < totalColBatch; floorCb++)
        {
            uint32_t floorN = floorCb + 1U < totalColBatch
                ? static_cast<uint32_t>(maxWeightColOneTurn)
                : weightCol_ - floorCb *
                    static_cast<uint32_t>(maxWeightColOneTurn);
            floorCommandsPerTile +=
                static_cast<uint64_t>(channelNum_) * 2ULL *
                DirectB2K128LoadCommandCount(floorN);
        }
        uint64_t floorColBatches =
            floorTiles * totalColBatch;
        uint64_t floorChannels =
            floorColBatches * channelNum_;
        uint64_t floorPrimaryCommands =
            floorTiles * floorCommandsPerTile;
        uint64_t floorPrimaryBytes =
            floorTiles * static_cast<uint64_t>(xCol_) *
            weightCol_ / 2ULL;
        uint64_t floorSecondaryCommands =
            floorTiles *
            (2ULL + static_cast<uint64_t>(totalColBatch) *
                (static_cast<uint64_t>(channelNum_) + 1ULL));
        uint64_t floorSecondaryBytes =
            floorLogicalTokens *
                (static_cast<uint64_t>(xCol_) + sizeof(half) +
                 static_cast<uint64_t>(weightCol_) * sizeof(half)) +
            floorTiles * static_cast<uint64_t>(channelNum_) *
                weightCol_ * sizeof(uint64_t);
        uint64_t floorCubeWork =
            floorAlignedRows * static_cast<uint64_t>(xCol_) *
            weightCol_ * CUBE_COMPONENTS_PER_PASS_MSD;
#if defined(GMM_FLOOR_FULL_CURRENT_LAYOUT_PHASEX_B2_PASS0_LOOKAHEAD)
        constexpr uint32_t fullCurrentLayoutFloorMode = 18U;
#else
        constexpr uint32_t fullCurrentLayoutFloorMode = 17U;
#endif
        WriteFloorReport(
            fullCurrentLayoutFloorMode, fullCurrentLayoutElapsed,
            floorTiles, floorColBatches, floorChannels,
            floorPrimaryCommands, floorPrimaryBytes,
            floorLogicalTokens, floorSecondaryCommands,
            floorSecondaryBytes, floorCubeWork);
#endif
    }

    // ============================================================
    // DecomposeX — 8-op V-pipe: int8 X -> x_high, x_low int4b_t
    //
    // Phase A: And(xSrc, 0x0F) -> xLowDst (extract low nibble BEFORE xSrc is overwritten)
    // Phase B: Cast(int8->half) -> Muls(1/16) -> Adds(-15/32) -> Cast(half->int4b_t, NONE) -> xHighDst
    // Phase C: Cast(And_result->half) -> Adds(-8) -> Cast(half->int4b_t, NONE) -> xLowDst
    //
    // CRITICAL: xSrc (transLT_) is overwritten by Phase B step 2 (Muls).
    // Phase A must extract low nibbles first. Phase C uses transLT_ as
    // half scratch so xHighDst (trans2LT_) is preserved.
    //
    // Input: xSrc [count] int8 in UB (= transLT_, will be overwritten)
    // Output: xHighDst [count/2] bytes (int4b_t packed pairs, in trans2LT_)
    // xLowDst [count/2] bytes (int4b_t packed pairs, centered [-8,7], in trans3LT_)
    // ============================================================
    template <bool isZN>
    __aicore__ inline void GMMA8W4MSDCompute<isZN>::DecomposeX(
        LocalTensor<int8_t> xSrc, uint32_t count,
        LocalTensor<int8_t> xHighDst, LocalTensor<int8_t> xLowDst)
    {
        // --- Phase A: extract low nibble while xSrc is still valid ---
        LocalTensor<int16_t> dst16 = xLowDst.ReinterpretCast<int16_t>();
        LocalTensor<int16_t> src16 = xSrc.ReinterpretCast<int16_t>();
        LocalTensor<int16_t> mask16 = maskLT_.ReinterpretCast<int16_t>();
        And(dst16, src16, mask16, count / 2);
        PipeBarrier<PIPE_V>();
        // --- Phase B: x_high (3 ops) ---
        LocalTensor<half> halfTmp = xHighDst.ReinterpretCast<half>();
        LocalTensor<half> halfDiv = xSrc.ReinterpretCast<half>();
        Cast(halfTmp, xSrc, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Muls(halfDiv, halfTmp, static_cast<half>(0.0625), count);
        PipeBarrier<PIPE_V>();
        Adds(halfDiv, halfDiv, static_cast<half>(-0.46875), count);
        PipeBarrier<PIPE_V>();
        LocalTensor<int4b_t> highOut = xHighDst.ReinterpretCast<int4b_t>();
        Cast(highOut, halfDiv, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        // --- Phase C: x_low (3 ops) ---
        Cast(halfDiv, xLowDst, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Adds(halfDiv, halfDiv, static_cast<half>(-8.0), count);
        PipeBarrier<PIPE_V>();
        LocalTensor<int4b_t> lowOut = xLowDst.ReinterpretCast<int4b_t>();
        Cast(lowOut, halfDiv, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
    }

    // Exact K256 integer producer for x = 16*high + low + 8:
    //
    //   high = arithmetic_shift_right(x, 4)
    //   low  = (x & 15) - 8
    //
    // Process two rows per scope iteration. vdintlv places the even lanes of
    // both source registers in one register and the odd lanes in the other;
    // merging those nibbles therefore writes two adjacent 128-byte packed-I4
    // rows with one store. The odd-row tail masks the second packed row.
    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::DecomposeXInt8ThreePlanePack(
        LocalTensor<int8_t> xSrc, uint32_t rowCount,
        LocalTensor<int8_t> xHighDst,
        LocalTensor<int8_t> xLowDst)
    {
        constexpr uint32_t CHANNEL_K = 256U;
        constexpr uint32_t PACKED_ROW_BYTES = CHANNEL_K / 2U;
        __ubuf__ int8_t *srcAddr =
            reinterpret_cast<__ubuf__ int8_t *>(
                xSrc.GetPhyAddr());
        __ubuf__ int8_t *highAddr =
            reinterpret_cast<__ubuf__ int8_t *>(
                xHighDst.GetPhyAddr());
        __ubuf__ int8_t *lowAddr =
            reinterpret_cast<__ubuf__ int8_t *>(
                xLowDst.GetPhyAddr());

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<int8_t> srcReg0;
            MicroAPI::RegTensor<int8_t> srcReg1;
            MicroAPI::RegTensor<int8_t> highReg0;
            MicroAPI::RegTensor<int8_t> highReg1;
            MicroAPI::RegTensor<int8_t> lowReg0;
            MicroAPI::RegTensor<int8_t> lowReg1;
            MicroAPI::RegTensor<int8_t> evenReg;
            MicroAPI::RegTensor<int8_t> oddReg;
            MicroAPI::RegTensor<int8_t> packedReg;
            MicroAPI::RegTensor<int8_t> nibbleMaskReg;
            MicroAPI::RegTensor<int8_t> lowOffsetReg;
            MicroAPI::MaskReg allB8 =
                MicroAPI::CreateMask<
                    uint8_t, MicroAPI::MaskPattern::ALL>();
            MicroAPI::MaskReg packedStoreMask;

            MicroAPI::Duplicate<
                int8_t, MicroAPI::MaskMergeMode::ZEROING>(
                nibbleMaskReg, static_cast<int8_t>(15), allB8);
            MicroAPI::Duplicate<
                int8_t, MicroAPI::MaskMergeMode::ZEROING>(
                lowOffsetReg, PHASE_X_LOW_OFFSET_MSD, allB8);

            for (uint16_t row = 0U;
                 row < static_cast<uint16_t>(rowCount); row += 2U)
            {
                uint32_t rowOffset =
                    static_cast<uint32_t>(row) * CHANNEL_K;
                MicroAPI::DataCopy<
                    int8_t, MicroAPI::LoadDist::DIST_NORM>(
                    srcReg0, srcAddr + rowOffset);
                MicroAPI::DataCopy<
                    int8_t, MicroAPI::LoadDist::DIST_NORM>(
                    srcReg1, srcAddr + rowOffset + CHANNEL_K);

                MicroAPI::ShiftRights(
                    highReg0, srcReg0,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::ShiftRights(
                    highReg1, srcReg1,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::And(
                    lowReg0, srcReg0, nibbleMaskReg, allB8);
                MicroAPI::And(
                    lowReg1, srcReg1, nibbleMaskReg, allB8);
                MicroAPI::Sub(
                    lowReg0, lowOffsetReg, lowReg0, allB8);
                MicroAPI::Sub(
                    lowReg1, lowOffsetReg, lowReg1, allB8);

                MicroAPI::DeInterleave<int8_t>(
                    evenReg, oddReg, highReg0, highReg1);
                MicroAPI::And(
                    evenReg, evenReg, nibbleMaskReg, allB8);
                MicroAPI::And(
                    oddReg, oddReg, nibbleMaskReg, allB8);
                MicroAPI::ShiftLefts(
                    oddReg, oddReg,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::Or(
                    packedReg, evenReg, oddReg, allB8);
                uint32_t packedStoreBytes =
                    row + 1U < rowCount
                        ? PACKED_ROW_BYTES * 2U
                        : PACKED_ROW_BYTES;
                packedStoreMask =
                    MicroAPI::UpdateMask<uint8_t>(packedStoreBytes);
                MicroAPI::DataCopy<
                    int8_t,
                    MicroAPI::StoreDist::DIST_NORM_B8>(
                    highAddr +
                        static_cast<uint32_t>(row) *
                            PACKED_ROW_BYTES,
                    packedReg, packedStoreMask);

                MicroAPI::DeInterleave<int8_t>(
                    evenReg, oddReg, lowReg0, lowReg1);
                MicroAPI::And(
                    evenReg, evenReg, nibbleMaskReg, allB8);
                MicroAPI::And(
                    oddReg, oddReg, nibbleMaskReg, allB8);
                MicroAPI::ShiftLefts(
                    oddReg, oddReg,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::Or(
                    packedReg, evenReg, oddReg, allB8);
                packedStoreBytes =
                    row + 1U < rowCount
                        ? PACKED_ROW_BYTES * 2U
                        : PACKED_ROW_BYTES;
                packedStoreMask =
                    MicroAPI::UpdateMask<uint8_t>(packedStoreBytes);
                MicroAPI::DataCopy<
                    int8_t,
                    MicroAPI::StoreDist::DIST_NORM_B8>(
                    lowAddr +
                        static_cast<uint32_t>(row) *
                            PACKED_ROW_BYTES,
                    packedReg, packedStoreMask);
            }
        }
    }

    // Full-Q8 row-major producer. Two adjacent K256 groups from the same
    // source row form one contiguous 256-byte packed-I4 segment. This is the
    // validated Q-pair DeInterleave contract and avoids any compact-to-
    // strided UB publication boundary.
    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::DecomposeXInt8ThreePlanePairStack(
        LocalTensor<int8_t> xSrc, uint32_t rowCount,
        LocalTensor<int8_t> xHighDst,
        LocalTensor<int8_t> xLowDst,
        uint32_t sourceRowStride,
        uint32_t packedRowStride)
    {
        constexpr uint32_t CHANNEL_K = 256U;
        __ubuf__ int8_t *srcAddr =
            reinterpret_cast<__ubuf__ int8_t *>(
                xSrc.GetPhyAddr());
        __ubuf__ int8_t *highAddr =
            reinterpret_cast<__ubuf__ int8_t *>(
                xHighDst.GetPhyAddr());
        __ubuf__ int8_t *lowAddr =
            reinterpret_cast<__ubuf__ int8_t *>(
                xLowDst.GetPhyAddr());

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<int8_t> srcReg0;
            MicroAPI::RegTensor<int8_t> srcReg1;
            MicroAPI::RegTensor<int8_t> highReg0;
            MicroAPI::RegTensor<int8_t> highReg1;
            MicroAPI::RegTensor<int8_t> lowReg0;
            MicroAPI::RegTensor<int8_t> lowReg1;
            MicroAPI::RegTensor<int8_t> evenReg;
            MicroAPI::RegTensor<int8_t> oddReg;
            MicroAPI::RegTensor<int8_t> packedReg;
            MicroAPI::RegTensor<int8_t> nibbleMaskReg;
            MicroAPI::RegTensor<int8_t> lowOffsetReg;
            MicroAPI::MaskReg allB8 =
                MicroAPI::CreateMask<
                    uint8_t, MicroAPI::MaskPattern::ALL>();

            MicroAPI::Duplicate<
                int8_t, MicroAPI::MaskMergeMode::ZEROING>(
                nibbleMaskReg, static_cast<int8_t>(15), allB8);
            MicroAPI::Duplicate<
                int8_t, MicroAPI::MaskMergeMode::ZEROING>(
                lowOffsetReg, PHASE_X_LOW_OFFSET_MSD, allB8);

            for (uint16_t row = 0U;
                 row < static_cast<uint16_t>(rowCount); row++)
            {
                uint32_t rowOffset =
                    static_cast<uint32_t>(row) * sourceRowStride;
                MicroAPI::DataCopy<
                    int8_t, MicroAPI::LoadDist::DIST_NORM>(
                    srcReg0, srcAddr + rowOffset);
                MicroAPI::DataCopy<
                    int8_t, MicroAPI::LoadDist::DIST_NORM>(
                    srcReg1, srcAddr + rowOffset + CHANNEL_K);

                MicroAPI::ShiftRights(
                    highReg0, srcReg0,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::ShiftRights(
                    highReg1, srcReg1,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::And(
                    lowReg0, srcReg0, nibbleMaskReg, allB8);
                MicroAPI::And(
                    lowReg1, srcReg1, nibbleMaskReg, allB8);
                MicroAPI::Sub(
                    lowReg0, lowOffsetReg, lowReg0, allB8);
                MicroAPI::Sub(
                    lowReg1, lowOffsetReg, lowReg1, allB8);

                MicroAPI::DeInterleave<int8_t>(
                    evenReg, oddReg, highReg0, highReg1);
                MicroAPI::And(
                    evenReg, evenReg, nibbleMaskReg, allB8);
                MicroAPI::And(
                    oddReg, oddReg, nibbleMaskReg, allB8);
                MicroAPI::ShiftLefts(
                    oddReg, oddReg,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::Or(
                    packedReg, evenReg, oddReg, allB8);
                MicroAPI::DataCopy<
                    int8_t,
                    MicroAPI::StoreDist::DIST_NORM_B8>(
                    highAddr +
                        static_cast<uint32_t>(row) *
                            packedRowStride,
                    packedReg, allB8);

                MicroAPI::DeInterleave<int8_t>(
                    evenReg, oddReg, lowReg0, lowReg1);
                MicroAPI::And(
                    evenReg, evenReg, nibbleMaskReg, allB8);
                MicroAPI::And(
                    oddReg, oddReg, nibbleMaskReg, allB8);
                MicroAPI::ShiftLefts(
                    oddReg, oddReg,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::Or(
                    packedReg, evenReg, oddReg, allB8);
                MicroAPI::DataCopy<
                    int8_t,
                    MicroAPI::StoreDist::DIST_NORM_B8>(
                    lowAddr +
                        static_cast<uint32_t>(row) *
                            packedRowStride,
                    packedReg, allB8);
            }
        }
    }

    // Odd-Q tail for the full-row Phase-X layout. Pack one K256 channel per
    // source row into 128 bytes while preserving the complete-X source stride
    // and complete-plane destination stride. A zero second register lets the
    // same vdintlv packing contract as the paired path produce the first
    // packed half without reading a nonexistent neighboring channel.
    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::DecomposeXInt8ThreePlaneSingleStack(
        LocalTensor<int8_t> xSrc, uint32_t rowCount,
        LocalTensor<int8_t> xHighDst,
        LocalTensor<int8_t> xLowDst,
        uint32_t sourceRowStride,
        uint32_t packedRowStride)
    {
        constexpr uint32_t CHANNEL_K = 256U;
        constexpr uint32_t PACKED_ROW_BYTES = CHANNEL_K / 2U;
        __ubuf__ int8_t *srcAddr =
            reinterpret_cast<__ubuf__ int8_t *>(
                xSrc.GetPhyAddr());
        __ubuf__ int8_t *highAddr =
            reinterpret_cast<__ubuf__ int8_t *>(
                xHighDst.GetPhyAddr());
        __ubuf__ int8_t *lowAddr =
            reinterpret_cast<__ubuf__ int8_t *>(
                xLowDst.GetPhyAddr());

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<int8_t> srcReg;
            MicroAPI::RegTensor<int8_t> zeroReg;
            MicroAPI::RegTensor<int8_t> highReg;
            MicroAPI::RegTensor<int8_t> lowReg;
            MicroAPI::RegTensor<int8_t> evenReg;
            MicroAPI::RegTensor<int8_t> oddReg;
            MicroAPI::RegTensor<int8_t> packedReg;
            MicroAPI::RegTensor<int8_t> nibbleMaskReg;
            MicroAPI::RegTensor<int8_t> lowOffsetReg;
            MicroAPI::MaskReg allB8 =
                MicroAPI::CreateMask<
                    uint8_t, MicroAPI::MaskPattern::ALL>();
            uint32_t packedStoreBytes = PACKED_ROW_BYTES;
            MicroAPI::MaskReg packedStoreMask =
                MicroAPI::UpdateMask<uint8_t>(packedStoreBytes);

            MicroAPI::Duplicate<
                int8_t, MicroAPI::MaskMergeMode::ZEROING>(
                zeroReg, static_cast<int8_t>(0), allB8);
            MicroAPI::Duplicate<
                int8_t, MicroAPI::MaskMergeMode::ZEROING>(
                nibbleMaskReg, static_cast<int8_t>(15), allB8);
            MicroAPI::Duplicate<
                int8_t, MicroAPI::MaskMergeMode::ZEROING>(
                lowOffsetReg, PHASE_X_LOW_OFFSET_MSD, allB8);

            for (uint16_t row = 0U;
                 row < static_cast<uint16_t>(rowCount); row++)
            {
                uint32_t sourceOffset =
                    static_cast<uint32_t>(row) * sourceRowStride;
                uint32_t packedOffset =
                    static_cast<uint32_t>(row) * packedRowStride;
                MicroAPI::DataCopy<
                    int8_t, MicroAPI::LoadDist::DIST_NORM>(
                    srcReg, srcAddr + sourceOffset);

                MicroAPI::ShiftRights(
                    highReg, srcReg,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::And(
                    highReg, highReg, nibbleMaskReg, allB8);
                MicroAPI::DeInterleave<int8_t>(
                    evenReg, oddReg, highReg, zeroReg);
                MicroAPI::And(
                    evenReg, evenReg, nibbleMaskReg, allB8);
                MicroAPI::And(
                    oddReg, oddReg, nibbleMaskReg, allB8);
                MicroAPI::ShiftLefts(
                    oddReg, oddReg,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::Or(
                    packedReg, evenReg, oddReg, allB8);
                MicroAPI::DataCopy<
                    int8_t,
                    MicroAPI::StoreDist::DIST_NORM_B8>(
                    highAddr + packedOffset,
                    packedReg, packedStoreMask);

                MicroAPI::And(
                    lowReg, srcReg, nibbleMaskReg, allB8);
                MicroAPI::Sub(
                    lowReg, lowOffsetReg, lowReg, allB8);
                MicroAPI::DeInterleave<int8_t>(
                    evenReg, oddReg, lowReg, zeroReg);
                MicroAPI::And(
                    evenReg, evenReg, nibbleMaskReg, allB8);
                MicroAPI::And(
                    oddReg, oddReg, nibbleMaskReg, allB8);
                MicroAPI::ShiftLefts(
                    oddReg, oddReg,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::Or(
                    packedReg, evenReg, oddReg, allB8);
                MicroAPI::DataCopy<
                    int8_t,
                    MicroAPI::StoreDist::DIST_NORM_B8>(
                    lowAddr + packedOffset,
                    packedReg, packedStoreMask);
            }
        }
    }

#ifdef GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL
    // Combined full-Q8 producer.  Derive H and L from one UB base so the
    // compiler sees a single output object, matching the proven physical
    // row contract [H Q0..Q7 | L Q0..Q7].
    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::DecomposeXInt8ThreePlanePairStackCombined(
        LocalTensor<int8_t> xSrc, uint32_t rowCount,
        LocalTensor<int8_t> packedDst,
        uint32_t sourceRowStride,
        uint32_t packedRowStride,
        uint32_t packedPairOffset)
    {
        constexpr uint32_t CHANNEL_K = 256U;
        __ubuf__ int8_t *srcAddr =
            reinterpret_cast<__ubuf__ int8_t *>(
                xSrc.GetPhyAddr());
        __ubuf__ int8_t *packedAddr =
            reinterpret_cast<__ubuf__ int8_t *>(
                packedDst.GetPhyAddr());
        __ubuf__ int8_t *highAddr =
            packedAddr + packedPairOffset;
        __ubuf__ int8_t *lowAddr =
            packedAddr + packedRowStride / 2U + packedPairOffset;

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<int8_t> srcReg0;
            MicroAPI::RegTensor<int8_t> srcReg1;
            MicroAPI::RegTensor<int8_t> highReg0;
            MicroAPI::RegTensor<int8_t> highReg1;
            MicroAPI::RegTensor<int8_t> lowReg0;
            MicroAPI::RegTensor<int8_t> lowReg1;
            MicroAPI::RegTensor<int8_t> evenReg;
            MicroAPI::RegTensor<int8_t> oddReg;
            MicroAPI::RegTensor<int8_t> packedReg;
            MicroAPI::RegTensor<int8_t> nibbleMaskReg;
            MicroAPI::RegTensor<int8_t> lowOffsetReg;
            MicroAPI::MaskReg allB8 =
                MicroAPI::CreateMask<
                    uint8_t, MicroAPI::MaskPattern::ALL>();

            MicroAPI::Duplicate<
                int8_t, MicroAPI::MaskMergeMode::ZEROING>(
                nibbleMaskReg, static_cast<int8_t>(15), allB8);
            MicroAPI::Duplicate<
                int8_t, MicroAPI::MaskMergeMode::ZEROING>(
                lowOffsetReg, PHASE_X_LOW_OFFSET_MSD, allB8);

            for (uint16_t row = 0U;
                 row < static_cast<uint16_t>(rowCount); row++)
            {
                uint32_t rowOffset =
                    static_cast<uint32_t>(row) * sourceRowStride;
                MicroAPI::DataCopy<
                    int8_t, MicroAPI::LoadDist::DIST_NORM>(
                    srcReg0, srcAddr + rowOffset);
                MicroAPI::DataCopy<
                    int8_t, MicroAPI::LoadDist::DIST_NORM>(
                    srcReg1, srcAddr + rowOffset + CHANNEL_K);

                MicroAPI::ShiftRights(
                    highReg0, srcReg0,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::ShiftRights(
                    highReg1, srcReg1,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::And(
                    lowReg0, srcReg0, nibbleMaskReg, allB8);
                MicroAPI::And(
                    lowReg1, srcReg1, nibbleMaskReg, allB8);
                MicroAPI::Sub(
                    lowReg0, lowOffsetReg, lowReg0, allB8);
                MicroAPI::Sub(
                    lowReg1, lowOffsetReg, lowReg1, allB8);

                MicroAPI::DeInterleave<int8_t>(
                    evenReg, oddReg, highReg0, highReg1);
                MicroAPI::And(
                    evenReg, evenReg, nibbleMaskReg, allB8);
                MicroAPI::And(
                    oddReg, oddReg, nibbleMaskReg, allB8);
                MicroAPI::ShiftLefts(
                    oddReg, oddReg,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::Or(
                    packedReg, evenReg, oddReg, allB8);
                MicroAPI::DataCopy<
                    int8_t,
                    MicroAPI::StoreDist::DIST_NORM_B8>(
                    highAddr +
                        static_cast<uint32_t>(row) * packedRowStride,
                    packedReg, allB8);

                MicroAPI::DeInterleave<int8_t>(
                    evenReg, oddReg, lowReg0, lowReg1);
                MicroAPI::And(
                    evenReg, evenReg, nibbleMaskReg, allB8);
                MicroAPI::And(
                    oddReg, oddReg, nibbleMaskReg, allB8);
                MicroAPI::ShiftLefts(
                    oddReg, oddReg,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::Or(
                    packedReg, evenReg, oddReg, allB8);
                MicroAPI::DataCopy<
                    int8_t,
                    MicroAPI::StoreDist::DIST_NORM_B8>(
                    lowAddr +
                        static_cast<uint32_t>(row) * packedRowStride,
                    packedReg, allB8);
            }
        }
    }
#endif


    // ============================================================
    // CopyXToL1ZZ — UB(linear int4b_t) -> L1(ZZ fractal) per-row scatter (MTE3)
    // ============================================================
    template <bool isZN>
    __aicore__ inline void GMMA8W4MSDCompute<isZN>::CopyXToL1ZZ(
        LocalTensor<int8_t> ubSrc, LocalTensor<int8_t> l1Dst,
        int64_t curTokenNum, int64_t curTokenAligned,
        uint32_t kOffset, uint32_t effectiveK,
        uint32_t l1FullK)
    {
        uint32_t kThis = effectiveK > 0 ? effectiveK : kPerPass_;
        uint32_t kFull = l1FullK > 0 ? l1FullK : kPerPass_;
        uint32_t i4BytesPerRow = kThis / 2;
        uint32_t i4FullBytesPerRow = kFull / 2;
        uint16_t zzBlkCount = static_cast<uint16_t>(
            i4BytesPerRow / INT8_PER_BLOCK_MSD);
        DataCopyParams zzScatterP = {zzBlkCount, 1, 0,
                                     static_cast<uint16_t>(ROWS_FOR_MMAD_MSD - 1)};
        uint32_t kFractalOffset =
            (kOffset / 64U) * INT8_PER_FRAC_MSD;

        int32_t zzTurns = static_cast<int32_t>(
            (curTokenAligned + ROWS_FOR_MMAD_MSD - 1) / ROWS_FOR_MMAD_MSD);

        for (int32_t t = 0; t < zzTurns; t++)
        {
            int32_t curRowNum = (t < zzTurns - 1)
                                    ? static_cast<int32_t>(ROWS_FOR_MMAD_MSD)
                                    : static_cast<int32_t>(curTokenNum - ROWS_FOR_MMAD_MSD * t);
            if (curRowNum <= 0)
                curRowNum = 0;
            for (int32_t r = 0; r < curRowNum; r++)
            {
                uint32_t ubOff = (t * ROWS_FOR_MMAD_MSD + r) * i4BytesPerRow;
                uint32_t l1Off =
                    t * ROWS_FOR_MMAD_MSD * i4FullBytesPerRow +
                    r * INT8_PER_BLOCK_MSD + kFractalOffset;
                DataCopy(l1Dst[l1Off], ubSrc[ubOff], zzScatterP);
            }
        }
    }

    // ============================================================
    // LoadXInt4ToL0A — L1[ZZ](int4b_t) -> L0A via LoadData (MTE1)
    // ============================================================
    template <bool isZN>
    __aicore__ inline void GMMA8W4MSDCompute<isZN>::LoadXInt4ToL0A(
        LocalTensor<int8_t> xL1, int64_t curTokenAligned,
        LocalTensor<int4b_t> l0aDst)
    {
        LocalTensor<int4b_t> srcI4 = xL1.ReinterpretCast<int4b_t>();

        int32_t turns = static_cast<int32_t>(
            (curTokenAligned + ROWS_FOR_MMAD_MSD - 1) / ROWS_FOR_MMAD_MSD);
        uint32_t kBytes = kPerPass_ / 2;
        uint8_t kFracs = static_cast<uint8_t>(
            kBytes * ROWS_FOR_MMAD_MSD / INT8_PER_FRAC_MSD);
        for (int32_t i = 0; i < turns; i++)
        {
            uint32_t srcOff = i * ROWS_FOR_MMAD_MSD * kBytes;
            uint32_t dstOff = i * ROWS_FOR_MMAD_MSD * kBytes;

            LoadData(l0aDst[dstOff * 2], srcI4[srcOff * 2],
                     {0, kFracs, 1, 0, 0, false, 0});
        }
    }

    // Load one complete Q8 high or low plane. Phase X stores the eight
    // channel images consecutively in L1, so one 32-fractal transfer
    // preserves their per-channel K256 offsets in resident L0A.
    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::LoadFullQ8PlaneToL0A(
        LocalTensor<int8_t> xL1, uint32_t alignedRows,
        LocalTensor<int4b_t> l0aDst)
    {
        LocalTensor<int4b_t> srcI4 =
            xL1.ReinterpretCast<int4b_t>();
        uint32_t packedBytes =
            alignedRows * xCol_ / 2U;
        uint8_t fractals = static_cast<uint8_t>(
            packedBytes / INT8_PER_FRAC_MSD);
        LoadData(l0aDst, srcI4,
                 {0, fractals, 1, 0, 0, false, 0});
    }

#ifdef GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL
    // Load the complete [H Q8 | L Q8] L1 image in one 64-fractal command.
    // Its logical-int4 offsets are identical to the two separate plane loads:
    // high starts at zero and low starts at alignedRows*K2048.
    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::LoadFullQ8CombinedToL0A(
        LocalTensor<int8_t> xL1, uint32_t alignedRows,
        LocalTensor<int4b_t> l0aDst)
    {
        LocalTensor<int4b_t> srcI4 =
            xL1.ReinterpretCast<int4b_t>();
        uint32_t packedBytes = alignedRows * xCol_;
        uint8_t fractals = static_cast<uint8_t>(
            packedBytes / INT8_PER_FRAC_MSD);
        LoadData(l0aDst, srcI4,
                 {0, fractals, 1, 0, 0, false, 0});
    }
#endif

    // ============================================================
    // PrefetchWeightToL1 — GM -> L1 directly (MTE2, no UB staging)
    // ============================================================
    template <bool isZN>
    __aicore__ inline void GMMA8W4MSDCompute<isZN>::PrefetchWeightToL1(
        uint32_t curChannel, uint32_t colBatch, uint32_t groupIdx,
        LocalTensor<int8_t> wL1)
    {
        uint32_t totalNG = weightCol_ / 16;
        uint32_t ngStart = colBatch * maxWeightColOneTurn / 16;
        uint32_t ngCount = maxWeightColOneTurn / 16;
        // Clamp ngCount for partial last colBatch
        if (ngStart + ngCount > totalNG)
        {
            ngCount = totalNG - ngStart;
        }
        uint32_t kfStart = curChannel * (weightK_ / 64);
        uint32_t kfCount = kPerPass_ / 64;

        uint16_t blockCount = static_cast<uint16_t>(kfCount);
        uint16_t blockLen = static_cast<uint16_t>(ngCount * 16);
        uint16_t srcStride = static_cast<uint16_t>(totalNG * 16 - blockLen);

        uint64_t wGmOffset = static_cast<uint64_t>(groupIdx) * xCol_ * weightCol_ / 2 +
                             static_cast<uint64_t>(kfStart * totalNG + ngStart) * 512;

        DataCopyParams params = {blockCount, blockLen, srcStride, 0};
        DataCopy<int8_t>(wL1, weightGm[wGmOffset], params);
    }

    // ============================================================
    // LoadWeightToL0B — L1 -> L0B via LoadData (MTE1), int4b_t
    // ============================================================
    template <bool isZN>
    __aicore__ inline void GMMA8W4MSDCompute<isZN>::LoadWeightToL0B(
        LocalTensor<int8_t> wL1, LocalTensor<int4b_t> l0bDst,
        uint32_t curColCount)
    {
        LocalTensor<int4b_t> srcI4 = wL1.ReinterpretCast<int4b_t>();
        uint32_t totalBytes = kPerPass_ * curColCount / 2;
        uint8_t totalFracs = static_cast<uint8_t>(totalBytes / INT8_PER_FRAC_MSD);
        if (totalFracs == 0)
            totalFracs = 1;
        LoadData(l0bDst, srcI4,
                 {0, totalFracs, 1, 0, 0, false, 0});
    }

    // Load one compact K128 half of a staged K256 I4ZN image from L1 into
    // one 32-KiB B2 bank. PrefetchWeightToL1 stores the four K64 source rows
    // contiguously in L1, so each adjacent K64 pair is a contiguous K128
    // payload even when the selected N batch is smaller than physical N.
    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::LoadWeightK128FromL1ToL0B(
        LocalTensor<int8_t> wL1, uint32_t directPass,
        uint32_t curColCount, LocalTensor<int4b_t> l0bDst)
    {
        constexpr uint32_t K128 = 128U;
        LocalTensor<int4b_t> srcI4 =
            wL1.ReinterpretCast<int4b_t>();
        uint32_t passElems = K128 * curColCount;
        uint32_t passBytes = passElems / 2U;
        uint8_t totalFracs = static_cast<uint8_t>(
            passBytes / INT8_PER_FRAC_MSD);
        if (totalFracs == 0U)
            totalFracs = 1U;
        LoadData(l0bDst, srcI4[directPass * passElems],
                 {0, totalFracs, 1, 0, 0, false, 0});
    }

    // Load one K128 packed-I4ZN pass directly from GM into B2. Partial-N
    // batches occupy two K64 source spans separated by the unselected N
    // groups, so their exact compact B2 image requires two loads. A full-N
    // pass has contiguous K64 spans and can use one repeat sequence.
    template <bool isZN>
    __aicore__ inline uint32_t
    GMMA8W4MSDCompute<isZN>::DirectB2K128LoadCommandCount(
        uint32_t curColCount)
    {
#if defined(GMM_WEIGHT_DIRECT_B2_K128_SINGLE_LOAD_PROBE)
        constexpr uint32_t K64_PER_PASS = 2U;
        constexpr uint32_t MAX_LOAD_DATA_2D_REPEATS = 255U;
        uint32_t ngCount = curColCount / 16U;
        uint32_t totalNG = weightCol_ / 16U;
        if (ngCount == totalNG &&
            ngCount * K64_PER_PASS <= MAX_LOAD_DATA_2D_REPEATS)
        {
            return 1U;
        }
#else
        (void)curColCount;
#endif
        return 2U;
    }

    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::LoadWeightDirectToL0B(
        uint32_t curChannel, uint32_t colBatch,
        uint32_t groupIdx, uint32_t directPass,
        uint32_t curColCount,
        LocalTensor<int4b_t> l0bDst)
    {
        constexpr uint32_t K64 = 64U;
        constexpr uint32_t K64_PER_PASS = 2U;
        uint32_t totalNG = weightCol_ / 16U;
        uint32_t ngStart =
            colBatch * maxWeightColOneTurn / 16U;
        uint32_t ngCount = curColCount / 16U;
        uint32_t firstK64 = directPass * K64_PER_PASS;

        LoadData2DParams directParams;
        directParams.startIndex = 0U;
        directParams.repeatTimes =
            static_cast<uint8_t>(ngCount);
        directParams.srcStride = 1U;
        directParams.dstGap = 0U;
        directParams.ifTranspose = false;

        LocalTensor<int8_t> l0bBytes =
            l0bDst.ReinterpretCast<int8_t>();
#if defined(GMM_WEIGHT_DIRECT_B2_K128_SINGLE_LOAD_PROBE)
        constexpr uint32_t MAX_LOAD_DATA_2D_REPEATS = 255U;
        uint32_t k128FractalCount = ngCount * K64_PER_PASS;
        if (ngCount == totalNG &&
            k128FractalCount <= MAX_LOAD_DATA_2D_REPEATS)
        {
            uint32_t kfStart =
                curChannel * (weightK_ / K64) + firstK64;
            uint64_t gmOffset =
                static_cast<uint64_t>(groupIdx) *
                    xCol_ * weightCol_ / 2U +
                static_cast<uint64_t>(
                    kfStart * totalNG + ngStart) *
                    INT8_PER_FRAC_MSD;
            directParams.repeatTimes =
                static_cast<uint8_t>(k128FractalCount);
            LoadData<int8_t>(l0bBytes, weightGm[gmOffset], directParams);
            return;
        }
#endif
        for (uint32_t localK64 = 0U;
             localK64 < K64_PER_PASS; localK64++)
        {
            uint32_t kfStart =
                curChannel * (weightK_ / K64) +
                firstK64 + localK64;
            uint64_t gmOffset =
                static_cast<uint64_t>(groupIdx) *
                    xCol_ * weightCol_ / 2U +
                static_cast<uint64_t>(
                    kfStart * totalNG + ngStart) *
                    INT8_PER_FRAC_MSD;
            uint32_t b2ByteOffset =
                localK64 * ngCount * INT8_PER_FRAC_MSD;
            LoadData<int8_t>(
                l0bBytes[b2ByteOffset],
                weightGm[gmOffset], directParams);
        }
    }

#if defined(GMM_FLOOR_MODE_ACTIVE)
    // Hypothetical K128-major packed-weight floor. One K128 pass occupies a
    // contiguous DIRECT_K*N/2-byte range, so a single LoadData2D command can
    // publish its complete compact B2 image. RunFloor supplies a linear GM
    // cursor that stays within the active expert's real packed byte region;
    // the resulting B2 contents deliberately have no numerical meaning for
    // the production I4ZN layout.
    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::LoadWeightDirectToL0BK128Contiguous(
        uint64_t gmByteOffset, uint32_t curColCount,
        LocalTensor<int4b_t> l0bDst)
    {
        constexpr uint32_t DIRECT_K = 128U;
        uint32_t payloadBytes = DIRECT_K * curColCount / 2U;
        uint32_t fractalCount = payloadBytes / INT8_PER_FRAC_MSD;

        LoadData2DParams params;
        params.startIndex = 0U;
        params.repeatTimes = static_cast<uint8_t>(fractalCount);
        params.srcStride = 1U;
        params.dstGap = 0U;
        params.ifTranspose = false;
        LoadData<int8_t>(
            l0bDst.ReinterpretCast<int8_t>(),
            weightGm[gmByteOffset], params);
    }

#endif

    // Load one real I4ZN K64 span at an arbitrary N start.  At N1024 the
    // 64 adjacent N fractals occupy exactly one 32-KiB B2 bank, so the
    // complete pass is published by one LoadData2D command without changing
    // the model's packed-weight representation.
    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::LoadWeightDirectK64ToL0B(
        uint32_t curChannel, uint32_t nStart,
        uint32_t groupIdx, uint32_t k64Pass,
        uint32_t curColCount,
        LocalTensor<int4b_t> l0bDst)
    {
        constexpr uint32_t K64 = 64U;
        uint32_t totalNG = weightCol_ / 16U;
        uint32_t ngStart = nStart / 16U;
        uint32_t ngCount = curColCount / 16U;
        uint32_t kfStart =
            curChannel * (weightK_ / K64) + k64Pass;
        uint64_t gmOffset =
            static_cast<uint64_t>(groupIdx) *
                xCol_ * weightCol_ / 2U +
            static_cast<uint64_t>(kfStart * totalNG + ngStart) *
                INT8_PER_FRAC_MSD;

        LoadData2DParams params;
        params.startIndex = 0U;
        params.repeatTimes = static_cast<uint8_t>(ngCount);
        params.srcStride = 1U;
        params.dstGap = 0U;
        params.ifTranspose = false;
        LoadData<int8_t>(
            l0bDst.ReinterpretCast<int8_t>(),
            weightGm[gmOffset], params);
    }

#if defined(GMM_FLOOR_MODE_ACTIVE)
    // One legal 512-byte I4ZN fractal at the exact production K64 command
    // site.  This preserves command count/ownership while removing payload
    // service from the current N1024/N512 mixed geometry.
    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::LoadWeightDirectK64ToL0BMinPayload(
        uint32_t curChannel, uint32_t nStart,
        uint32_t groupIdx, uint32_t k64Pass,
        LocalTensor<int4b_t> l0bDst)
    {
        constexpr uint32_t K64 = 64U;
        uint32_t totalNG = weightCol_ / 16U;
        uint32_t ngStart = nStart / 16U;
        uint32_t kfStart =
            curChannel * (weightK_ / K64) + k64Pass;
        uint64_t gmOffset =
            static_cast<uint64_t>(groupIdx) *
                xCol_ * weightCol_ / 2U +
            static_cast<uint64_t>(kfStart * totalNG + ngStart) *
                INT8_PER_FRAC_MSD;

        LoadData2DParams params;
        params.startIndex = 0U;
        params.repeatTimes = 1U;
        params.srcStride = 1U;
        params.dstGap = 0U;
        params.ifTranspose = false;
        LoadData<int8_t>(
            l0bDst.ReinterpretCast<int8_t>(),
            weightGm[gmOffset], params);
    }

    // One actual-I4ZN K128 span is contiguous only when the selected N1024
    // batch is the tensor's complete physical N. The caller enforces that
    // condition before issuing this full-64-KiB B2 transfer.
    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::LoadWeightDirectK128FullNToL0B(
        uint32_t curChannel, uint32_t groupIdx,
        uint32_t k128Pass, LocalTensor<int4b_t> l0bDst)
    {
        constexpr uint32_t K64 = 64U;
        constexpr uint32_t K64_PER_PASS = 2U;
        uint32_t totalNG = weightCol_ / 16U;
        uint32_t firstK64 = k128Pass * K64_PER_PASS;
        uint32_t kfStart =
            curChannel * (weightK_ / K64) + firstK64;
        uint64_t gmOffset =
            static_cast<uint64_t>(groupIdx) *
                xCol_ * weightCol_ / 2U +
            static_cast<uint64_t>(kfStart * totalNG) *
                INT8_PER_FRAC_MSD;
        uint32_t fractals = totalNG * K64_PER_PASS;

        LoadData2DParams params;
        params.startIndex = 0U;
        params.repeatTimes = static_cast<uint8_t>(fractals);
        params.srcStride = 1U;
        params.dstGap = 0U;
        params.ifTranspose = false;
        LoadData<int8_t>(
            l0bDst.ReinterpretCast<int8_t>(),
            weightGm[gmOffset], params);
    }

    // Preserve the direct-B2 command topology while reducing each command to
    // the minimum legal LoadData2D payload: one 512-byte fractal.  This is a
    // command-issue floor, not a 32-byte GM transaction marker.
    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::LoadWeightDirectToL0BMinPayload(
        uint32_t curChannel, uint32_t colBatch,
        uint32_t groupIdx, uint32_t directPass,
        uint32_t curColCount,
        LocalTensor<int4b_t> l0bDst)
    {
        constexpr uint32_t K64 = 64U;
        constexpr uint32_t K64_PER_PASS = 2U;
        uint32_t totalNG = weightCol_ / 16U;
        uint32_t ngStart =
            colBatch * maxWeightColOneTurn / 16U;
        uint32_t ngCount = curColCount / 16U;
        uint32_t firstK64 = directPass * K64_PER_PASS;

        LoadData2DParams params;
        params.startIndex = 0U;
        params.repeatTimes = 1U;
        params.srcStride = 1U;
        params.dstGap = 0U;
        params.ifTranspose = false;
        LocalTensor<int8_t> l0bBytes =
            l0bDst.ReinterpretCast<int8_t>();

#if defined(GMM_WEIGHT_DIRECT_B2_K128_SINGLE_LOAD_PROBE)
        constexpr uint32_t MAX_LOAD_DATA_2D_REPEATS = 255U;
        if (ngCount == totalNG &&
            ngCount * K64_PER_PASS <= MAX_LOAD_DATA_2D_REPEATS)
        {
            uint32_t kfStart =
                curChannel * (weightK_ / K64) + firstK64;
            uint64_t gmOffset =
                static_cast<uint64_t>(groupIdx) *
                    xCol_ * weightCol_ / 2U +
                static_cast<uint64_t>(
                    kfStart * totalNG + ngStart) *
                    INT8_PER_FRAC_MSD;
            LoadData<int8_t>(l0bBytes, weightGm[gmOffset], params);
            return;
        }
#endif
        for (uint32_t localK64 = 0U;
             localK64 < K64_PER_PASS; localK64++)
        {
            uint32_t kfStart =
                curChannel * (weightK_ / K64) +
                firstK64 + localK64;
            uint64_t gmOffset =
                static_cast<uint64_t>(groupIdx) *
                    xCol_ * weightCol_ / 2U +
                static_cast<uint64_t>(
                    kfStart * totalNG + ngStart) *
                    INT8_PER_FRAC_MSD;
            LoadData<int8_t>(
                l0bBytes[localK64 * INT8_PER_FRAC_MSD],
                weightGm[gmOffset], params);
        }
    }

    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::WriteFloorField(
        uint32_t fieldIndex, uint64_t value)
    {
        constexpr uint32_t BASE_BITS = 11U;
        constexpr uint64_t BASE_MASK = (1ULL << BASE_BITS) - 1ULL;
        uint32_t outputOffset = 4U + fieldIndex * 4U;
        for (uint32_t digit = 0U; digit < 4U; digit++)
        {
            yGm.SetValue(
                outputOffset + digit,
                static_cast<half>(static_cast<int32_t>(
                    (value >> (digit * BASE_BITS)) & BASE_MASK)));
        }
    }

    // marker/version/mode/field_count followed by ten uint64 fields:
    // elapsed, tiles, col-batch instances, channel instances,
    // primary commands/bytes, logical tokens, secondary commands/bytes,
    // and mode-specific work units (MACs or vector elements).
    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::WriteFloorReport(
        uint32_t mode, uint64_t elapsed,
        uint64_t tiles, uint64_t colBatches,
        uint64_t channels, uint64_t primaryCommands,
        uint64_t primaryBytes, uint64_t logicalTokens,
        uint64_t secondaryCommands, uint64_t secondaryBytes,
        uint64_t workUnits)
    {
         yGm.SetValue(0U, static_cast<half>(static_cast<int>(366)));
        // Modes 17/18 follow the numerical production path.  Version 2
        // distinguishes the promoted three-MMAD radix-7 schedule from saved
        // version-1 captures of the former four-MMAD implementation.
        uint32_t floorVersion =
            (mode == 17U || mode == 18U) ? 2U : 1U;
         yGm.SetValue(1U, static_cast<half>(static_cast<int>(floorVersion)));
         yGm.SetValue(2U, static_cast<half>(static_cast<int>(mode)));
         yGm.SetValue(3U, static_cast<half>(static_cast<int>(10)));
        WriteFloorField(0U, elapsed);
        WriteFloorField(1U, tiles);
        WriteFloorField(2U, colBatches);
        WriteFloorField(3U, channels);
        WriteFloorField(4U, primaryCommands);
        WriteFloorField(5U, primaryBytes);
        WriteFloorField(6U, logicalTokens);
        WriteFloorField(7U, secondaryCommands);
        WriteFloorField(8U, secondaryBytes);
        WriteFloorField(9U, workUnits);
    }

    // Modes 16/23 reuse the production Phase-X producer but leave the
    // numerical epilogue synthetic. Keep it in helpers so neither composite
    // floor can accidentally duplicate the compulsory X read.
    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::SetupFloorPhaseX()
    {
        uint32_t maxAlignedRows = AlignUp(
            static_cast<uint32_t>(maxOneTurnToken),
            ROWS_FOR_MMAD_MSD);
#if defined(GMM_FLOOR_TOTAL_GM_PHASEX_CUBE_K128_PIPELINE)
        // Preserve mode 16's historical setup cost.  Current production and
        // mode 23 construct the nibble mask in a vector register, so the new
        // current-geometry Phase-X floor must not execute this dead UB fill.
        LocalTensor<int16_t> mask16 =
            maskLT_.ReinterpretCast<int16_t>();
        Duplicate<int16_t>(
            mask16, static_cast<int16_t>(0x0F0F),
            maxAlignedRows * phaseXK_ / 2U);
#endif

        uint32_t onesSliceBytes =
            maxAlignedRows * phaseXK_ / 2U;
        LocalTensor<int16_t> onesTmp16 =
            transLT_.ReinterpretCast<int16_t>();
        Duplicate<int16_t>(
            onesTmp16, PHASE_X_PACKED_CORRECTION_MSD,
            onesSliceBytes / 2U);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        LocalTensor<int8_t> onesL1 = onesL1_.Get<int8_t>();
        for (uint32_t kOffset = 0U; kOffset < kPerPass_;
             kOffset += phaseXK_)
        {
            uint32_t effectiveK =
                kPerPass_ - kOffset < phaseXK_
                    ? kPerPass_ - kOffset : phaseXK_;
            CopyXToL1ZZ(
                transLT_, onesL1,
                static_cast<int64_t>(maxAlignedRows),
                static_cast<int64_t>(maxAlignedRows),
                kOffset, effectiveK);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::LoadFloorPhaseXTile(
        uint32_t rows, uint32_t alignedRows,
        int64_t tokenOffset)
    {
        DataCopy(
            transLT_,
            xGm[static_cast<uint64_t>(tokenOffset) * xCol_],
            {static_cast<uint16_t>(rows),
             static_cast<uint16_t>(
                 xCol_ / INT8_PER_BLOCK_MSD), 0, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);

#if defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL)
        uint32_t packedRowStride = xCol_;
#else
        uint32_t packedRowStride = xCol_ / 2U;
#endif
        uint32_t pairedChannels = channelNum_ & ~1U;
        for (uint32_t firstQ = 0U;
             firstQ < pairedChannels; firstQ += 2U)
        {
            uint32_t sourceOffset = firstQ * kPerPass_;
            uint32_t packedOffset = sourceOffset / 2U;
#if defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL)
            DecomposeXInt8ThreePlanePairStackCombined(
                transLT_[sourceOffset], rows, trans2LT_,
                xCol_, packedRowStride, packedOffset);
#else
            DecomposeXInt8ThreePlanePairStack(
                transLT_[sourceOffset], rows,
                trans2LT_[packedOffset],
                trans3LT_[packedOffset],
                xCol_, packedRowStride);
#endif
        }
        if (pairedChannels != channelNum_)
        {
            uint32_t tailSourceOffset =
                pairedChannels * kPerPass_;
            uint32_t tailPackedOffset =
                tailSourceOffset / 2U;
#if defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL)
            DecomposeXInt8ThreePlaneSingleStack(
                transLT_[tailSourceOffset], rows,
                trans2LT_[tailPackedOffset],
                trans2LT_[xCol_ / 2U + tailPackedOffset],
                xCol_, packedRowStride);
#else
            DecomposeXInt8ThreePlaneSingleStack(
                transLT_[tailSourceOffset], rows,
                trans2LT_[tailPackedOffset],
                trans3LT_[tailPackedOffset],
                xCol_, packedRowStride);
#endif
        }

        if (alignedRows > rows)
        {
#if defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL)
            LocalTensor<int16_t> highLow16 =
                trans2LT_.ReinterpretCast<int16_t>();
            uint32_t planeI16 = xCol_ / 4U;
            uint32_t rowI16 = xCol_ / 2U;
#else
            LocalTensor<int16_t> high16 =
                trans2LT_.ReinterpretCast<int16_t>();
            LocalTensor<int16_t> low16 =
                trans3LT_.ReinterpretCast<int16_t>();
            uint32_t rowI16 = xCol_ / 4U;
#endif
            for (uint32_t row = rows; row < alignedRows; row++)
            {
#if defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL)
                Duplicate<int16_t>(
                    highLow16[row * rowI16], 0, planeI16);
                Duplicate<int16_t>(
                    highLow16[row * rowI16 + planeI16],
                    PHASE_X_PACKED_PAD_MSD, planeI16);
#else
                Duplicate<int16_t>(
                    high16[row * rowI16], 0, rowI16);
                Duplicate<int16_t>(
                    low16[row * rowI16],
                    PHASE_X_PACKED_PAD_MSD, rowI16);
#endif
            }
            PipeBarrier<PIPE_V>();
        }

        LocalTensor<int8_t> highL1 = xHighL1_.Get<int8_t>();
#if !defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL)
        LocalTensor<int8_t> lowL1 = xLowL1_.Get<int8_t>();
#endif
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
#if defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL)
        uint32_t planeBytes = alignedRows * xCol_ / 2U;
        DataCopyParams scatter = {
            static_cast<uint16_t>(
                xCol_ / 2U / INT8_PER_BLOCK_MSD),
            1U, 0U,
            static_cast<uint16_t>(ROWS_FOR_MMAD_MSD - 1U)};
        for (uint32_t row = 0U; row < alignedRows; row++)
        {
            DataCopy(
                highL1[row * INT8_PER_BLOCK_MSD],
                trans2LT_[row * xCol_], scatter);
            DataCopy(
                highL1[planeBytes + row * INT8_PER_BLOCK_MSD],
                trans2LT_[row * xCol_ + xCol_ / 2U], scatter);
        }
#else
        CopyXToL1ZZ(
            trans2LT_, highL1, alignedRows, alignedRows,
            0U, xCol_, xCol_);
        CopyXToL1ZZ(
            trans3LT_, lowL1, alignedRows, alignedRows,
            0U, xCol_, xCol_);
#endif
        SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
        SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);

        // L0A remains consumer-owned until the tile's final colbatch.  The
        // caller returns M_MTE1(ID0) only after every Cube read is complete.
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        LocalTensor<int4b_t> l0a = l0aBuf_.Get<int4b_t>();
        uint32_t planeElems = alignedRows * xCol_;
#if defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL) && \
    defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL_ONE_MTE1)
        LoadFullQ8CombinedToL0A(highL1, alignedRows, l0a);
#elif defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL)
        LoadFullQ8PlaneToL0A(highL1, alignedRows, l0a);
        LoadFullQ8PlaneToL0A(
            highL1[alignedRows * xCol_ / 2U],
            alignedRows, l0a[planeElems]);
#else
        LoadFullQ8PlaneToL0A(highL1, alignedRows, l0a);
        LoadFullQ8PlaneToL0A(
            lowL1, alignedRows, l0a[planeElems]);
#endif
        LoadXInt4ToL0A(
            onesL1_.Get<int8_t>(), alignedRows,
            l0a[planeElems * 2U]);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
    }

    template <bool isZN>
    __aicore__ inline void GMMA8W4MSDCompute<isZN>::RunFloor()
    {
        constexpr uint32_t DIRECT_K = 128U;
        constexpr uint32_t DIRECT_PASSES = 2U;
        constexpr uint32_t DIRECT_BANK_ELEMS = DIRECT_K * 512U;
        uint64_t tiles = 0ULL;
        uint64_t colBatches = 0ULL;
        uint64_t channels = 0ULL;
        uint64_t primaryCommands = 0ULL;
        uint64_t primaryBytes = 0ULL;
        uint64_t logicalTokens = 0ULL;
        uint64_t secondaryCommands = 0ULL;
        uint64_t secondaryBytes = 0ULL;
        uint64_t workUnits = 0ULL;
        uint32_t mode = 0U;
        uint64_t start = ReadGmmProfileCounter();

#if defined(GMM_FLOOR_EMPTY)
        mode = 7U;
        PipeBarrier<PIPE_ALL>();
#elif defined(GMM_FLOOR_WEIGHT_DIRECT_B2) || \
      defined(GMM_FLOOR_WEIGHT_DIRECT_B2_MIN_PAYLOAD) || \
      defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K128_CONTIG)
#if defined(GMM_FLOOR_WEIGHT_DIRECT_B2)
        mode = 1U;
#elif defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K128_CONTIG)
        mode = 8U;
#else
        mode = 2U;
#endif
        LocalTensor<int4b_t> l0bBase = l0bBuf_.Get<int4b_t>();
        LocalTensor<int4b_t> l0bPing = l0bBase;
        LocalTensor<int4b_t> l0bPong =
            l0bBase[DIRECT_BANK_ELEMS];
        SetFlag<HardEvent::M_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::M_MTE2>(EVENT_ID3);
        bool weightReadyPending = false;
        event_t pendingWeightEvent = EVENT_ID2;
        int64_t passedTokenNum = 0;
        for (uint32_t groupIdx = 0U; groupIdx < groupNum_; groupIdx++)
        {
            int64_t expertTokenNum = static_cast<int64_t>(
                groupTokensGm.GetValue(groupIdx));
            if (expertTokenNum <= 0)
                continue;
            int64_t iterTimes =
                (expertTokenNum + maxOneTurnToken - 1) /
                maxOneTurnToken;
            int64_t tailTokenNum = expertTokenNum -
                maxOneTurnToken * (iterTimes - 1);
            for (int64_t iter = 0; iter < iterTimes; iter++)
            {
                int64_t curTokenNum = iter < iterTimes - 1
                    ? maxOneTurnToken : tailTokenNum;
#if defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K128_CONTIG)
                // Every physical M tile rereads the same expert weights, as
                // production does. Within the tile, consume that expert's
                // real packed allocation linearly in hypothetical
                // [N-batch][Q][K128-pass] order.
                uint64_t contiguousWeightByteOffset =
                    static_cast<uint64_t>(groupIdx) *
                    xCol_ * weightCol_ / 2U;
#endif
                tiles++;
                logicalTokens += static_cast<uint64_t>(curTokenNum);
                for (uint32_t cb = 0U; cb < totalColBatch; cb++)
                {
                    uint32_t n = cb + 1U < totalColBatch
                        ? static_cast<uint32_t>(maxWeightColOneTurn)
                        : weightCol_ - cb *
                            static_cast<uint32_t>(maxWeightColOneTurn);
                    colBatches++;
                    for (uint32_t q = 0U; q < channelNum_; q++)
                    {
                        channels++;
                        for (uint32_t pass = 0U;
                             pass < DIRECT_PASSES; pass++)
                        {
                            bool ping = (pass & 1U) == 0U;
                            event_t eventId = ping ? EVENT_ID2 : EVENT_ID3;
                            WaitFlag<HardEvent::M_MTE2>(eventId);
#if defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K128_CONTIG)
                            LoadWeightDirectToL0BK128Contiguous(
                                contiguousWeightByteOffset, n,
                                ping ? l0bPing : l0bPong);
                            contiguousWeightByteOffset +=
                                static_cast<uint64_t>(DIRECT_K) * n / 2U;
#elif defined(GMM_FLOOR_WEIGHT_DIRECT_B2)
                            LoadWeightDirectToL0B(
                                q, cb, groupIdx, pass, n,
                                ping ? l0bPing : l0bPong);
#else
                            LoadWeightDirectToL0BMinPayload(
                                q, cb, groupIdx, pass, n,
                                ping ? l0bPing : l0bPong);
#endif
                            SetFlag<HardEvent::MTE2_M>(eventId);
                            if (weightReadyPending)
                            {
                                WaitFlag<HardEvent::MTE2_M>(
                                    pendingWeightEvent);
                                SetFlag<HardEvent::M_MTE2>(
                                    pendingWeightEvent);
                            }
                            pendingWeightEvent = eventId;
                            weightReadyPending = true;
#if defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K128_CONTIG)
                            uint32_t commandsThisPass = 1U;
#else
                            uint32_t commandsThisPass =
                                DirectB2K128LoadCommandCount(n);
#endif
                            primaryCommands += commandsThisPass;
#if defined(GMM_FLOOR_WEIGHT_DIRECT_B2) || \
    defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K128_CONTIG)
                            primaryBytes +=
                                static_cast<uint64_t>(DIRECT_K) * n / 2U;
#else
                            primaryBytes +=
                                static_cast<uint64_t>(commandsThisPass) *
                                INT8_PER_FRAC_MSD;
#endif
                        }
                    }
                }
            }
            passedTokenNum += expertTokenNum;
        }
        (void)passedTokenNum;
        if (weightReadyPending)
        {
            WaitFlag<HardEvent::MTE2_M>(pendingWeightEvent);
            SetFlag<HardEvent::M_MTE2>(pendingWeightEvent);
        }
        WaitFlag<HardEvent::M_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::M_MTE2>(EVENT_ID3);
#elif defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K64_N1024) || \
      defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K64_N1024_MIN_PAYLOAD) || \
      defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K64_N768)
#if defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K64_N1024_MIN_PAYLOAD)
        mode = 24U;
#elif defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K64_N768)
        mode = 25U;
#else
        mode = 20U;
#endif
#if defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K64_N768)
        constexpr uint32_t WIDE_N = 768U;
#else
        constexpr uint32_t WIDE_N = 1024U;
#endif
        constexpr uint32_t K64 = 64U;
        // This experiment is intentionally limited to the four full-model
        // geometries: every logical N is a sequence of N1024 batches with at
        // most one N512 remainder.  Reject any other remainder before
        // publishing B2 ownership, because the fallback K128/N path has only
        // a 32-KiB bank and is safe here specifically for N512.
#if defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K64_N768)
        if (weightCol_ == 0U || (weightCol_ % WIDE_N) != 0U)
#else
        if ((weightCol_ % 512U) != 0U)
#endif
        {
            WriteFloorReport(
                mode, ReadGmmProfileCounter() - start,
                0ULL, 0ULL, 0ULL, 0ULL, 0ULL,
                0ULL, 0ULL, 0ULL, 0ULL);
            return;
        }
        LocalTensor<int4b_t> l0bBase = l0bBuf_.Get<int4b_t>();
        LocalTensor<int4b_t> l0bPing = l0bBase;
        LocalTensor<int4b_t> l0bPong =
            l0bBase[DIRECT_BANK_ELEMS];
        SetFlag<HardEvent::M_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::M_MTE2>(EVENT_ID3);
        bool weightReadyPending = false;
        event_t pendingWeightEvent = EVENT_ID2;
        uint32_t wideBatchCount = weightCol_ / WIDE_N;
        uint32_t remainderN = weightCol_ - wideBatchCount * WIDE_N;
        uint32_t adaptiveBatchCount =
            wideBatchCount + (remainderN != 0U ? 1U : 0U);

        for (uint32_t groupIdx = 0U; groupIdx < groupNum_; groupIdx++)
        {
            int64_t expertTokenNum = static_cast<int64_t>(
                groupTokensGm.GetValue(groupIdx));
            if (expertTokenNum <= 0)
                continue;
            int64_t iterTimes =
                (expertTokenNum + maxOneTurnToken - 1) /
                maxOneTurnToken;
            int64_t tailTokenNum = expertTokenNum -
                maxOneTurnToken * (iterTimes - 1);
            for (int64_t iter = 0; iter < iterTimes; iter++)
            {
                uint32_t curTokenNum = static_cast<uint32_t>(
                    iter < iterTimes - 1
                        ? maxOneTurnToken : tailTokenNum);
                tiles++;
                logicalTokens += curTokenNum;
                for (uint32_t cb = 0U; cb < adaptiveBatchCount; cb++)
                {
                    bool wide = cb < wideBatchCount;
                    uint32_t n = wide ? WIDE_N : remainderN;
                    uint32_t nStart = wide
                        ? cb * WIDE_N : wideBatchCount * WIDE_N;
                    uint32_t passes = wide ? 4U : DIRECT_PASSES;
                    colBatches++;
                    for (uint32_t q = 0U; q < channelNum_; q++)
                    {
                        channels++;
                        for (uint32_t pass = 0U; pass < passes; pass++)
                        {
                            bool ping = (pass & 1U) == 0U;
                            event_t eventId =
                                ping ? EVENT_ID2 : EVENT_ID3;
                            WaitFlag<HardEvent::M_MTE2>(eventId);
                            if (wide)
                            {
#if defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K64_N1024_MIN_PAYLOAD)
                                LoadWeightDirectK64ToL0BMinPayload(
                                    q, nStart, groupIdx, pass,
                                    ping ? l0bPing : l0bPong);
                                primaryBytes += INT8_PER_FRAC_MSD;
#else
                                LoadWeightDirectK64ToL0B(
                                    q, nStart, groupIdx, pass, n,
                                    ping ? l0bPing : l0bPong);
                                primaryBytes +=
                                    static_cast<uint64_t>(K64) * n / 2U;
#endif
                                primaryCommands++;
                            }
                            else
                            {
                                uint32_t currentCb = nStart /
                                    static_cast<uint32_t>(
                                        maxWeightColOneTurn);
#if defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K64_N1024_MIN_PAYLOAD)
                                LoadWeightDirectToL0BMinPayload(
                                    q, currentCb, groupIdx, pass, n,
                                    ping ? l0bPing : l0bPong);
#else
                                LoadWeightDirectToL0B(
                                    q, currentCb, groupIdx, pass, n,
                                    ping ? l0bPing : l0bPong);
#endif
                                uint32_t commandsThisPass =
                                    DirectB2K128LoadCommandCount(n);
                                primaryCommands += commandsThisPass;
#if defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K64_N1024_MIN_PAYLOAD)
                                primaryBytes +=
                                    static_cast<uint64_t>(
                                        commandsThisPass) *
                                    INT8_PER_FRAC_MSD;
#else
                                primaryBytes +=
                                    static_cast<uint64_t>(DIRECT_K) *
                                    n / 2U;
#endif
                            }
                            SetFlag<HardEvent::MTE2_M>(eventId);
                            if (weightReadyPending)
                            {
                                WaitFlag<HardEvent::MTE2_M>(
                                    pendingWeightEvent);
                                SetFlag<HardEvent::M_MTE2>(
                                    pendingWeightEvent);
                            }
                            pendingWeightEvent = eventId;
                            weightReadyPending = true;
                        }
                    }
                }
            }
        }
        if (weightReadyPending)
        {
            WaitFlag<HardEvent::MTE2_M>(pendingWeightEvent);
            SetFlag<HardEvent::M_MTE2>(pendingWeightEvent);
        }
        WaitFlag<HardEvent::M_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::M_MTE2>(EVENT_ID3);
#elif defined(GMM_FLOOR_WEIGHT_L1_K256_STAGED)
        mode = 10U;
        LocalTensor<int8_t> stagedPing = wL1Ping_.Get<int8_t>();
        LocalTensor<int8_t> stagedPong = wL1Pong_.Get<int8_t>();
        LocalTensor<int4b_t> stagedL0B = l0bBuf_.Get<int4b_t>();

        // Each L1 buffer starts producer-owned by MTE2. MTE2 fills the
        // current buffer while MTE1 compacts the previously filled buffer
        // into the single full-K256 L0B image.
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        bool stagedPending = false;
        event_t stagedPendingEvent = EVENT_ID0;
        LocalTensor<int8_t> stagedPendingL1 = stagedPing;
        uint32_t stagedPendingN = 0U;
        uint64_t stagedInstance = 0ULL;

        for (uint32_t groupIdx = 0U; groupIdx < groupNum_; groupIdx++)
        {
            int64_t expertTokenNum = static_cast<int64_t>(
                groupTokensGm.GetValue(groupIdx));
            if (expertTokenNum <= 0)
                continue;
            int64_t iterTimes =
                (expertTokenNum + maxOneTurnToken - 1) /
                maxOneTurnToken;
            int64_t tailTokenNum = expertTokenNum -
                maxOneTurnToken * (iterTimes - 1);
            for (int64_t iter = 0; iter < iterTimes; iter++)
            {
                int64_t curTokenNum = iter < iterTimes - 1
                    ? maxOneTurnToken : tailTokenNum;
                tiles++;
                logicalTokens += static_cast<uint64_t>(curTokenNum);
                for (uint32_t cb = 0U; cb < totalColBatch; cb++)
                {
                    uint32_t n = cb + 1U < totalColBatch
                        ? static_cast<uint32_t>(maxWeightColOneTurn)
                        : weightCol_ - cb *
                            static_cast<uint32_t>(maxWeightColOneTurn);
                    colBatches++;
                    for (uint32_t q = 0U; q < channelNum_; q++)
                    {
                        bool ping = (stagedInstance & 1ULL) == 0ULL;
                        event_t currentEvent =
                            ping ? EVENT_ID0 : EVENT_ID1;
                        LocalTensor<int8_t> currentL1 =
                            ping ? stagedPing : stagedPong;

                        WaitFlag<HardEvent::MTE1_MTE2>(currentEvent);
                        PrefetchWeightToL1(
                            q, cb, groupIdx, currentL1);
                        SetFlag<HardEvent::MTE2_MTE1>(currentEvent);
                        primaryCommands++;
                        primaryBytes +=
                            static_cast<uint64_t>(kPerPass_) * n / 2U;

                        if (stagedPending)
                        {
                            WaitFlag<HardEvent::MTE2_MTE1>(
                                stagedPendingEvent);
                            LoadWeightToL0B(
                                stagedPendingL1, stagedL0B,
                                stagedPendingN);
                            SetFlag<HardEvent::MTE1_MTE2>(
                                stagedPendingEvent);
                            secondaryCommands++;
                            secondaryBytes +=
                                static_cast<uint64_t>(kPerPass_) *
                                stagedPendingN / 2U;
                        }

                        stagedPending = true;
                        stagedPendingEvent = currentEvent;
                        stagedPendingL1 = currentL1;
                        stagedPendingN = n;
                        stagedInstance++;
                        channels++;
                    }
                }
            }
        }

        if (stagedPending)
        {
            WaitFlag<HardEvent::MTE2_MTE1>(stagedPendingEvent);
            LoadWeightToL0B(
                stagedPendingL1, stagedL0B, stagedPendingN);
            SetFlag<HardEvent::MTE1_MTE2>(stagedPendingEvent);
            secondaryCommands++;
            secondaryBytes +=
                static_cast<uint64_t>(kPerPass_) * stagedPendingN / 2U;
        }
        // Both release events are now queued after their buffer's final MTE1
        // read, so these waits drain the complete staged pipeline.
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
#elif defined(GMM_FLOOR_TOTAL_GM_WEIGHT_L1_K256_CUBE_PIPELINE) || \
      defined(GMM_FLOOR_TOTAL_GM_WEIGHT_L1_K256_K128_B2_CUBE_PIPELINE)
#if defined(GMM_FLOOR_TOTAL_GM_WEIGHT_L1_K256_K128_B2_CUBE_PIPELINE)
        mode = 15U;
#else
        mode = 14U;
#endif
        LocalTensor<int8_t> stagedPing = wL1Ping_.Get<int8_t>();
        LocalTensor<int8_t> stagedPong = wL1Pong_.Get<int8_t>();
        LocalTensor<int4b_t> stagedA = l0aBuf_.Get<int4b_t>();
        LocalTensor<int4b_t> stagedB = l0bBuf_.Get<int4b_t>();
#if defined(GMM_FLOOR_TOTAL_GM_WEIGHT_L1_K256_K128_B2_CUBE_PIPELINE)
        LocalTensor<int4b_t> stagedBPing = stagedB;
        LocalTensor<int4b_t> stagedBPong =
            stagedB[DIRECT_BANK_ELEMS];
#endif
        LocalTensor<int32_t> stagedC = l0cBuf_.Get<int32_t>();
        LocalTensor<half> stagedOutputSrc =
            tmpInt32LT_.ReinterpretCast<half>();

        // Each L1 buffer is filled one logical channel ahead. Once MTE1 has
        // copied the complete compact K256 image to B2, that L1 buffer is
        // immediately released so the next GM transfer can overlap the two
        // K128 Cube passes consuming the current B2 image.
        // Use the legacy proven single ready/release counter pair. The L1
        // address still alternates ping/pong; one logical weight is pending
        // at a time, so per-buffer event IDs are unnecessary.
        // RunFloor() is entered before Process() seeds the production event
        // counters.  Seed every ownership chain consumed by this mode:
        // L1 is initially writable, L0A/L0B are initially free for MTE1,
        // and L0C is initially free for Cube.
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
#if defined(GMM_FLOOR_TOTAL_GM_WEIGHT_L1_K256_K128_B2_CUBE_PIPELINE)
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
#endif
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        int64_t passedTokenNum = 0;

        for (uint32_t groupIdx = 0U; groupIdx < groupNum_; groupIdx++)
        {
            int64_t expertTokenNum = static_cast<int64_t>(
                groupTokensGm.GetValue(groupIdx));
            if (expertTokenNum <= 0)
                continue;
            int64_t iterTimes =
                (expertTokenNum + maxOneTurnToken - 1) /
                maxOneTurnToken;
            int64_t tailTokenNum = expertTokenNum -
                maxOneTurnToken * (iterTimes - 1);
            for (int64_t iter = 0; iter < iterTimes; iter++)
            {
                uint32_t curTokenNum = static_cast<uint32_t>(
                    iter < iterTimes - 1
                        ? maxOneTurnToken : tailTokenNum);
                int64_t tokenOffset = passedTokenNum +
                    iter * maxOneTurnToken;
                uint32_t alignedRows = AlignUp(
                    curTokenNum, ROWS_FOR_MMAD_MSD);
                uint16_t m = static_cast<uint16_t>(alignedRows);
                uint32_t planeElems = alignedRows * xCol_;
                LocalTensor<int4b_t> highA = stagedA;
                LocalTensor<int4b_t> lowA =
                    stagedA[planeElems];
                LocalTensor<int4b_t> onesA =
                    stagedA[planeElems * 2U];
                uint32_t cRegion =
                    alignedRows * maxWeightColOneTurn;
                LocalTensor<int32_t> highC = stagedC;
                LocalTensor<int32_t> lowC = stagedC[cRegion];

                tiles++;
                logicalTokens += curTokenNum;

                DataCopy(transLT_,
                    xGm[static_cast<uint64_t>(tokenOffset) * xCol_],
                    {static_cast<uint16_t>(curTokenNum),
                     static_cast<uint16_t>(
                         xCol_ / INT8_PER_BLOCK_MSD), 0, 0});
                SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
                secondaryCommands++;
                secondaryBytes +=
                    static_cast<uint64_t>(curTokenNum) * xCol_;

                DataCopyParams perTokenParams = {
                    1U,
                    static_cast<uint16_t>(
                        curTokenNum * sizeof(half)),
                    0U, 0U};
                DataCopyPadParams noPad = {false, 0, 0, 0};
                DataCopyPad(perTokenScaleLT_,
                    perTokenScaleGm[tokenOffset],
                    perTokenParams, noPad);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                secondaryCommands++;
                secondaryBytes +=
                    static_cast<uint64_t>(curTokenNum) * sizeof(half);

                uint32_t instances = totalColBatch * channelNum_;
                if (instances == 0U)
                    continue;

                // Prime logical instance zero into L1 ping.
                uint32_t firstN = totalColBatch > 1U
                    ? static_cast<uint32_t>(maxWeightColOneTurn)
                    : weightCol_;
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                PrefetchWeightToL1(
                    0U, 0U, groupIdx, stagedPing);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                primaryCommands++;
                primaryBytes +=
                    static_cast<uint64_t>(kPerPass_) * firstN / 2U;

                for (uint32_t instance = 0U;
                     instance < instances; instance++)
                {
                    uint32_t cb = instance / channelNum_;
                    uint32_t q = instance - cb * channelNum_;
                    uint32_t n = cb + 1U < totalColBatch
                        ? static_cast<uint32_t>(maxWeightColOneTurn)
                        : weightCol_ - cb *
                            static_cast<uint32_t>(maxWeightColOneTurn);
                    uint16_t nCur = static_cast<uint16_t>(n);
                    if (q == 0U)
                        colBatches++;
                    channels++;

                    bool ping = (instance & 1U) == 0U;
                    LocalTensor<int8_t> currentL1 =
                        ping ? stagedPing : stagedPong;

                    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
#if defined(GMM_FLOOR_TOTAL_GM_WEIGHT_L1_K256_K128_B2_CUBE_PIPELINE)
                    // Split the compact staged K256 image into two K128 B2
                    // banks. MTE1 may fill pong while Cube consumes ping;
                    // the next loop cannot reuse either bank until M
                    // publishes its matching release token.
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    LoadWeightK128FromL1ToL0B(
                        currentL1, 0U, n, stagedBPing);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                    LoadWeightK128FromL1ToL0B(
                        currentL1, 1U, n, stagedBPong);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
#else
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    LoadWeightToL0B(currentL1, stagedB, n);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
#endif

                    // Queue the following logical channel before Cube starts.
                    // It uses the alternate L1 buffer and may therefore run
                    // concurrently with the current K128 arithmetic stream.
                    if (instance + 1U < instances)
                    {
                        uint32_t nextInstance = instance + 1U;
                        uint32_t nextCb = nextInstance / channelNum_;
                        uint32_t nextQ =
                            nextInstance - nextCb * channelNum_;
                        uint32_t nextN =
                            nextCb + 1U < totalColBatch
                                ? static_cast<uint32_t>(
                                      maxWeightColOneTurn)
                                : weightCol_ - nextCb *
                                      static_cast<uint32_t>(
                                          maxWeightColOneTurn);
                        bool nextPing = (nextInstance & 1U) == 0U;
                        LocalTensor<int8_t> nextL1 =
                            nextPing ? stagedPing : stagedPong;
                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                        PrefetchWeightToL1(
                            nextQ, nextCb, groupIdx, nextL1);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                        primaryCommands++;
                        primaryBytes +=
                            static_cast<uint64_t>(kPerPass_) *
                            nextN / 2U;
                    }

                    // Compulsory packed-scale traffic shares MTE2 with the
                    // next-channel prefetch and is consumed after Cube.
                    uint64_t scaleOffset =
                        static_cast<uint64_t>(groupIdx) *
                            channelNum_ * weightCol_ +
                        static_cast<uint64_t>(q) * weightCol_ +
                        cb * maxWeightColOneTurn;
                    DataCopy<uint64_t>(
                        scaleInt64LT_, scaleGm[scaleOffset], n);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
                    secondaryCommands++;
                    secondaryBytes +=
                        static_cast<uint64_t>(n) * sizeof(uint64_t);

                    uint32_t channelAOffset =
                        q * alignedRows * kPerPass_;
                    LocalTensor<int4b_t> channelHighA =
                        highA[channelAOffset];
                    LocalTensor<int4b_t> channelLowA =
                        lowA[channelAOffset];
                    for (uint32_t pass = 0U;
                         pass < DIRECT_PASSES; pass++)
                    {
                        uint32_t passOffset =
                            pass * alignedRows * DIRECT_K;
#if !defined(GMM_FLOOR_TOTAL_GM_WEIGHT_L1_K256_K128_B2_CUBE_PIPELINE)
                        uint32_t weightOffset =
                            pass * DIRECT_K * n;
#endif
                        LocalTensor<int4b_t> passHighA =
                            channelHighA[passOffset];
                        LocalTensor<int4b_t> passLowA =
                            channelLowA[passOffset];
                        LocalTensor<int4b_t> passOnesA =
                            onesA[passOffset];
#if defined(GMM_FLOOR_TOTAL_GM_WEIGHT_L1_K256_K128_B2_CUBE_PIPELINE)
                        bool passPing = (pass & 1U) == 0U;
                        event_t passEvent =
                            passPing ? EVENT_ID0 : EVENT_ID1;
                        LocalTensor<int4b_t> passWeightB =
                            passPing ? stagedBPing : stagedBPong;
                        WaitFlag<HardEvent::MTE1_M>(passEvent);
#else
                        LocalTensor<int4b_t> passWeightB =
                            stagedB[weightOffset];
#endif
                        bool initialize = pass == 0U;
                        mad_s4(
                            (__cc__ int *)highC.GetPhyAddr(),
                            reinterpret_cast<__ca__ void *>(
                                passHighA.GetPhyAddr()),
                            reinterpret_cast<__cb__ void *>(
                                passWeightB.GetPhyAddr()),
                            m, static_cast<uint16_t>(DIRECT_K),
                            nCur, 0, false,
                            initialize, initialize);
                        mad_s4(
                            (__cc__ int *)lowC.GetPhyAddr(),
                            reinterpret_cast<__ca__ void *>(
                                passLowA.GetPhyAddr()),
                            reinterpret_cast<__cb__ void *>(
                                passWeightB.GetPhyAddr()),
                            m, static_cast<uint16_t>(DIRECT_K),
                            nCur, 0, false,
                            initialize, initialize);
                        mad_s4(
                            (__cc__ int *)lowC.GetPhyAddr(),
                            reinterpret_cast<__ca__ void *>(
                                passOnesA.GetPhyAddr()),
                            reinterpret_cast<__cb__ void *>(
                                passWeightB.GetPhyAddr()),
                            m, static_cast<uint16_t>(DIRECT_K),
                            nCur, 0, false, false, false);
                        mad_s4(
                            (__cc__ int *)lowC.GetPhyAddr(),
                            reinterpret_cast<__ca__ void *>(
                                passOnesA.GetPhyAddr()),
                            reinterpret_cast<__cb__ void *>(
                                passWeightB.GetPhyAddr()),
                            m, static_cast<uint16_t>(DIRECT_K),
                            nCur, 0, false, false, false);
                        workUnits +=
                            static_cast<uint64_t>(m) * DIRECT_K *
                            n * 4ULL;
#if defined(GMM_FLOOR_TOTAL_GM_WEIGHT_L1_K256_K128_B2_CUBE_PIPELINE)
                        SetFlag<HardEvent::M_MTE1>(passEvent);
#endif
                    }

                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
#if !defined(GMM_FLOOR_TOTAL_GM_WEIGHT_L1_K256_K128_B2_CUBE_PIPELINE)
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
#endif
                    SetFlag<HardEvent::M_FIX>(EVENT_ID3);
                    WaitFlag<HardEvent::M_FIX>(EVENT_ID3);
                    SetFlag<HardEvent::FIX_M>(EVENT_ID0);

                    if (q + 1U == channelNum_)
                    {
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        DataCopyParams outputParams = {
                            static_cast<uint16_t>(curTokenNum),
                            static_cast<uint16_t>(n / 16U), 0U,
                            static_cast<uint16_t>(
                                (weightCol_ - n) / 16U)};
                        DataCopy(
                            yGm[tokenOffset * weightCol_ +
                                cb * maxWeightColOneTurn],
                            stagedOutputSrc, outputParams);
                        SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
                        secondaryCommands++;
                        secondaryBytes +=
                            static_cast<uint64_t>(curTokenNum) * n *
                            sizeof(half);
                    }
                }
            }
            passedTokenNum += expertTokenNum;
        }

        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
#if defined(GMM_FLOOR_TOTAL_GM_WEIGHT_L1_K256_K128_B2_CUBE_PIPELINE)
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
#endif
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
#elif defined(GMM_FLOOR_TOTAL_GM) || \
      defined(GMM_FLOOR_TOTAL_GM_K128_CONTIG)
#if defined(GMM_FLOOR_TOTAL_GM_K128_CONTIG)
        mode = 9U;
#else
        mode = 3U;
#endif
        LocalTensor<int4b_t> l0bBase = l0bBuf_.Get<int4b_t>();
        LocalTensor<int4b_t> l0bPing = l0bBase;
        LocalTensor<int4b_t> l0bPong =
            l0bBase[DIRECT_BANK_ELEMS];
        LocalTensor<half> outputSrc =
            tmpInt32LT_.ReinterpretCast<half>();
        SetFlag<HardEvent::M_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::M_MTE2>(EVENT_ID3);
        bool weightReadyPending = false;
        event_t pendingWeightEvent = EVENT_ID2;
        int64_t passedTokenNum = 0;
        for (uint32_t groupIdx = 0U; groupIdx < groupNum_; groupIdx++)
        {
            int64_t expertTokenNum = static_cast<int64_t>(
                groupTokensGm.GetValue(groupIdx));
            if (expertTokenNum <= 0)
                continue;
            int64_t iterTimes =
                (expertTokenNum + maxOneTurnToken - 1) /
                maxOneTurnToken;
            int64_t tailTokenNum = expertTokenNum -
                maxOneTurnToken * (iterTimes - 1);
            for (int64_t iter = 0; iter < iterTimes; iter++)
            {
                int64_t curTokenNum = iter < iterTimes - 1
                    ? maxOneTurnToken : tailTokenNum;
                int64_t tokenOffset = passedTokenNum +
                    iter * maxOneTurnToken;
#if defined(GMM_FLOOR_TOTAL_GM_K128_CONTIG)
                // Preserve the exact per-tile weight byte volume while
                // consuming it as a hypothetical K128-major linear stream.
                uint64_t contiguousWeightByteOffset =
                    static_cast<uint64_t>(groupIdx) *
                    xCol_ * weightCol_ / 2U;
#endif
                tiles++;
                logicalTokens += static_cast<uint64_t>(curTokenNum);

                DataCopy(transLT_,
                    xGm[static_cast<uint64_t>(tokenOffset) * xCol_],
                    {static_cast<uint16_t>(curTokenNum),
                     static_cast<uint16_t>(
                         xCol_ / INT8_PER_BLOCK_MSD), 0, 0});
                SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
                secondaryCommands++;
                secondaryBytes +=
                    static_cast<uint64_t>(curTokenNum) * xCol_;

                DataCopyParams perTokenParams = {
                    1U,
                    static_cast<uint16_t>(
                        curTokenNum * sizeof(half)),
                    0U, 0U};
                DataCopyPadParams noPad = {false, 0, 0, 0};
                DataCopyPad(perTokenScaleLT_,
                    perTokenScaleGm[tokenOffset],
                    perTokenParams, noPad);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                secondaryCommands++;
                secondaryBytes +=
                    static_cast<uint64_t>(curTokenNum) * sizeof(half);

                for (uint32_t cb = 0U; cb < totalColBatch; cb++)
                {
                    uint32_t n = cb + 1U < totalColBatch
                        ? static_cast<uint32_t>(maxWeightColOneTurn)
                        : weightCol_ - cb *
                            static_cast<uint32_t>(maxWeightColOneTurn);
                    colBatches++;
                    for (uint32_t q = 0U; q < channelNum_; q++)
                    {
                        uint64_t scaleOffset =
                            static_cast<uint64_t>(groupIdx) *
                                channelNum_ * weightCol_ +
                            static_cast<uint64_t>(q) * weightCol_ +
                            cb * maxWeightColOneTurn;
                        DataCopy<uint64_t>(scaleInt64LT_,
                            scaleGm[scaleOffset], n);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
                        secondaryCommands++;
                        secondaryBytes +=
                            static_cast<uint64_t>(n) * sizeof(uint64_t);
                        channels++;
                        for (uint32_t pass = 0U;
                             pass < DIRECT_PASSES; pass++)
                        {
                            bool ping = (pass & 1U) == 0U;
                            event_t eventId = ping ? EVENT_ID2 : EVENT_ID3;
                            WaitFlag<HardEvent::M_MTE2>(eventId);
#if defined(GMM_FLOOR_TOTAL_GM_K128_CONTIG)
                            LoadWeightDirectToL0BK128Contiguous(
                                contiguousWeightByteOffset, n,
                                ping ? l0bPing : l0bPong);
                            contiguousWeightByteOffset +=
                                static_cast<uint64_t>(DIRECT_K) * n / 2U;
#else
                            LoadWeightDirectToL0B(
                                q, cb, groupIdx, pass, n,
                                ping ? l0bPing : l0bPong);
#endif
                            SetFlag<HardEvent::MTE2_M>(eventId);
                            if (weightReadyPending)
                            {
                                WaitFlag<HardEvent::MTE2_M>(
                                    pendingWeightEvent);
                                SetFlag<HardEvent::M_MTE2>(
                                    pendingWeightEvent);
                            }
                            pendingWeightEvent = eventId;
                            weightReadyPending = true;
#if defined(GMM_FLOOR_TOTAL_GM_K128_CONTIG)
                            primaryCommands++;
#else
                            primaryCommands +=
                                DirectB2K128LoadCommandCount(n);
#endif
                            primaryBytes +=
                                static_cast<uint64_t>(DIRECT_K) * n / 2U;
                        }
                    }

                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    DataCopyParams outputParams = {
                        static_cast<uint16_t>(curTokenNum),
                        static_cast<uint16_t>(n / 16U), 0U,
                        static_cast<uint16_t>((weightCol_ - n) / 16U)};
                    DataCopy(
                        yGm[tokenOffset * weightCol_ +
                            cb * maxWeightColOneTurn],
                        outputSrc, outputParams);
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
                    secondaryCommands++;
                    secondaryBytes +=
                        static_cast<uint64_t>(curTokenNum) * n *
                        sizeof(half);
                }
            }
            passedTokenNum += expertTokenNum;
        }
        if (weightReadyPending)
        {
            WaitFlag<HardEvent::MTE2_M>(pendingWeightEvent);
            SetFlag<HardEvent::M_MTE2>(pendingWeightEvent);
        }
        WaitFlag<HardEvent::M_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::M_MTE2>(EVENT_ID3);
#elif defined(GMM_FLOOR_WEIGHT_CUBE_K128_PIPELINE) || \
      defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_PIPELINE) || \
      defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_CONTIG_PIPELINE) || \
      defined(GMM_FLOOR_TOTAL_GM_PHASEX_CUBE_K128_PIPELINE) || \
      defined(GMM_FLOOR_TOTAL_GM_CUBE_RADIX7_PIPELINE) || \
      defined(GMM_FLOOR_WIDE_K64_COMPOSITE) || \
      defined(GMM_FLOOR_SINGLE_B2_K128_COMPOSITE)
#if defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_N1024_SINGLE_B2_RADIX7_PIPELINE)
        mode = 28U;
#elif defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_RADIX7_MIN_PAYLOAD_PIPELINE)
        mode = 29U;
#elif defined(GMM_FLOOR_TOTAL_GM_CUBE_M32_STACKED_K64_N1024_RADIX7_PIPELINE)
        mode = 27U;
#elif defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N768_RADIX7_PIPELINE)
        mode = 26U;
#elif defined(GMM_FLOOR_TOTAL_GM_PHASEX_CUBE_K64_N1024_RADIX7_PIPELINE)
        mode = 23U;
#elif defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_RADIX7_PIPELINE)
        mode = 22U;
#elif defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_ADAPTIVE_PIPELINE)
        mode = 21U;
#elif defined(GMM_FLOOR_TOTAL_GM_CUBE_RADIX7_PIPELINE)
        mode = 19U;
#elif defined(GMM_FLOOR_TOTAL_GM_PHASEX_CUBE_K128_PIPELINE)
        mode = 16U;
#elif defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_CONTIG_PIPELINE)
        mode = 13U;
#elif defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_PIPELINE)
        mode = 12U;
#else
        mode = 11U;
#endif
#if defined(GMM_FLOOR_WIDE_K64_COMPOSITE)
        // N1024 modes allow one N512 residual. N768 is deliberately a
        // slow-shape-only experiment and requires an exact N768 partition.
#if defined(GMM_FLOOR_K64_N768_COMPOSITE)
        bool floorWideGeometrySupported =
            weightCol_ != 0U && (weightCol_ % 768U) == 0U;
#else
        bool floorWideGeometrySupported =
            (weightCol_ % 512U) == 0U;
#endif
        if (!floorWideGeometrySupported)
        {
            WriteFloorReport(
                mode, ReadGmmProfileCounter() - start,
                0ULL, 0ULL, 0ULL, 0ULL, 0ULL,
                0ULL, 0ULL, 0ULL, 0ULL);
            return;
        }
#endif
#if defined(GMM_FLOOR_SINGLE_B2_K128_COMPOSITE)
        if (weightCol_ != 1024U || totalColBatch != 1U ||
            maxWeightColOneTurn != 1024U)
        {
            WriteFloorReport(
                mode, ReadGmmProfileCounter() - start,
                0ULL, 0ULL, 0ULL, 0ULL, 0ULL,
                0ULL, 0ULL, 0ULL, 0ULL);
            return;
        }
#endif
        LocalTensor<int4b_t> pipelineA =
            l0aBuf_.Get<int4b_t>();
        LocalTensor<int4b_t> pipelineB =
            l0bBuf_.Get<int4b_t>();
        LocalTensor<int4b_t> pipelineBPing = pipelineB;
        LocalTensor<int4b_t> pipelineBPong =
            pipelineB[DIRECT_BANK_ELEMS];
        LocalTensor<int32_t> pipelineC =
            l0cBuf_.Get<int32_t>();
#if defined(GMM_FLOOR_RADIX7_COMPOSITE)
#if defined(GMM_FLOOR_TOTAL_GM_CUBE_M32_STACKED_K64_N1024_RADIX7_PIPELINE)
        constexpr uint32_t floorCubeComponentsPerPass = 2U;
#else
        constexpr uint32_t floorCubeComponentsPerPass = 3U;
#endif
#else
        // Preserve modes 11/12/13/16/21 as historical four-MMAD controls.
        constexpr uint32_t floorCubeComponentsPerPass = 4U;
#endif
#if defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_CONTIG_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_PHASEX_CUBE_K128_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_RADIX7_PIPELINE) || \
    defined(GMM_FLOOR_WIDE_K64_COMPOSITE) || \
    defined(GMM_FLOOR_SINGLE_B2_K128_COMPOSITE)
        LocalTensor<half> pipelineOutputSrc =
            tmpInt32LT_.ReinterpretCast<half>();
#endif

        // Reproduce the production B2 ownership chain. The following pass is
        // issued to the alternate bank after the current pass becomes visible
        // to M, so GM transfer and Cube can overlap. Modes 11-13/19/21/22 use
        // arbitrary resident L0A; modes 16/23 publish the real H/L/constant
        // image. Numerical output is deliberately invalid in every floor.
        SetFlag<HardEvent::M_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::M_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
#if defined(GMM_FLOOR_REAL_PHASEX_COMPOSITE)
        SetupFloorPhaseX();
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
#endif
#if defined(GMM_FLOOR_WIDE_K64_COMPOSITE)
#if defined(GMM_FLOOR_K64_N768_COMPOSITE)
        constexpr uint32_t ADAPTIVE_WIDE_N = 768U;
#else
        constexpr uint32_t ADAPTIVE_WIDE_N = 1024U;
#endif
        constexpr uint32_t ADAPTIVE_K64 = 64U;
        uint32_t adaptiveWideBatches = weightCol_ / ADAPTIVE_WIDE_N;
        uint32_t adaptiveRemainderN =
            weightCol_ - adaptiveWideBatches * ADAPTIVE_WIDE_N;
        uint32_t adaptiveBatchCount =
            adaptiveWideBatches + (adaptiveRemainderN != 0U ? 1U : 0U);
        LocalTensor<uint64_t> adaptiveScale =
            transLT_.ReinterpretCast<uint64_t>();
#endif
        int64_t passedTokenNum = 0;

        for (uint32_t groupIdx = 0U; groupIdx < groupNum_; groupIdx++)
        {
            int64_t expertTokenNum = static_cast<int64_t>(
                groupTokensGm.GetValue(groupIdx));
            if (expertTokenNum <= 0)
                continue;
            int64_t iterTimes =
                (expertTokenNum + maxOneTurnToken - 1) /
                maxOneTurnToken;
            int64_t tailTokenNum = expertTokenNum -
                maxOneTurnToken * (iterTimes - 1);
            for (int64_t iter = 0; iter < iterTimes; iter++)
            {
                uint32_t curTokenNum = static_cast<uint32_t>(
                    iter < iterTimes - 1
                        ? maxOneTurnToken : tailTokenNum);
                int64_t tokenOffset = passedTokenNum +
                    iter * maxOneTurnToken;
#if defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_CONTIG_PIPELINE)
                // The cursor spans the expert's real packed allocation but
                // interprets it as hypothetical K128-major pass payloads.
                uint64_t contiguousWeightByteOffset =
                    static_cast<uint64_t>(groupIdx) *
                    xCol_ * weightCol_ / 2U;
#endif
                uint32_t alignedRows = AlignUp(
                    curTokenNum, ROWS_FOR_MMAD_MSD);
                uint16_t m = static_cast<uint16_t>(alignedRows);
                uint32_t planeElems = alignedRows * xCol_;
                LocalTensor<int4b_t> highA = pipelineA;
                LocalTensor<int4b_t> lowA =
                    pipelineA[planeElems];
                LocalTensor<int4b_t> onesA =
                    pipelineA[planeElems * 2U];
#if defined(GMM_FLOOR_WIDE_K64_COMPOSITE)
                uint32_t cRegion = alignedRows * ADAPTIVE_WIDE_N;
#else
                uint32_t cRegion =
                    alignedRows * maxWeightColOneTurn;
#endif
                LocalTensor<int32_t> highC = pipelineC;
                LocalTensor<int32_t> lowC = pipelineC[cRegion];

                tiles++;
                logicalTokens += curTokenNum;
#if defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_CONTIG_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_PHASEX_CUBE_K128_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_RADIX7_PIPELINE) || \
    defined(GMM_FLOOR_WIDE_K64_COMPOSITE) || \
    defined(GMM_FLOOR_SINGLE_B2_K128_COMPOSITE)
                // Tile-scoped compulsory reads. These use the same command
                // topology and byte counts as GMM_FLOOR_TOTAL_GM.
#if defined(GMM_FLOOR_REAL_PHASEX_COMPOSITE)
                // Match production ordering: the tiny per-token transfer is
                // queued first and becomes hidden beneath the X producer.
                DataCopyParams perTokenParams = {
                    1U,
                    static_cast<uint16_t>(
                        curTokenNum * sizeof(half)),
                    0U, 0U};
                DataCopyPadParams noPad = {false, 0, 0, 0};
                DataCopyPad(perTokenScaleLT_,
                    perTokenScaleGm[tokenOffset],
                    perTokenParams, noPad);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                secondaryCommands++;
                secondaryBytes +=
                    static_cast<uint64_t>(curTokenNum) * sizeof(half);

                LoadFloorPhaseXTile(
                    curTokenNum, alignedRows, tokenOffset);
                secondaryCommands++;
                secondaryBytes +=
                    static_cast<uint64_t>(curTokenNum) * xCol_;
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
#else
                DataCopy(transLT_,
                    xGm[static_cast<uint64_t>(tokenOffset) * xCol_],
                    {static_cast<uint16_t>(curTokenNum),
                     static_cast<uint16_t>(
                         xCol_ / INT8_PER_BLOCK_MSD), 0, 0});
                SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
                secondaryCommands++;
                secondaryBytes +=
                    static_cast<uint64_t>(curTokenNum) * xCol_;

                DataCopyParams perTokenParams = {
                    1U,
                    static_cast<uint16_t>(
                        curTokenNum * sizeof(half)),
                    0U, 0U};
                DataCopyPadParams noPad = {false, 0, 0, 0};
                DataCopyPad(perTokenScaleLT_,
                    perTokenScaleGm[tokenOffset],
                    perTokenParams, noPad);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                secondaryCommands++;
                secondaryBytes +=
                    static_cast<uint64_t>(curTokenNum) * sizeof(half);
#endif
#endif
#if defined(GMM_FLOOR_WIDE_K64_COMPOSITE)
                uint32_t floorBatchCount = adaptiveBatchCount;
#else
                uint32_t floorBatchCount = totalColBatch;
#endif
                for (uint32_t cb = 0U; cb < floorBatchCount; cb++)
                {
#if defined(GMM_FLOOR_WIDE_K64_COMPOSITE)
                    bool adaptiveWide = cb < adaptiveWideBatches;
                    uint32_t n = adaptiveWide
                        ? ADAPTIVE_WIDE_N : adaptiveRemainderN;
                    uint32_t nStart = adaptiveWide
                        ? cb * ADAPTIVE_WIDE_N
                        : adaptiveWideBatches * ADAPTIVE_WIDE_N;
                    uint32_t floorDirectK = adaptiveWide
                        ? ADAPTIVE_K64 : DIRECT_K;
                    uint32_t floorDirectPasses = adaptiveWide
                        ? 4U : DIRECT_PASSES;
#else
                    uint32_t n = cb + 1U < totalColBatch
                        ? static_cast<uint32_t>(maxWeightColOneTurn)
                        : weightCol_ - cb *
                            static_cast<uint32_t>(maxWeightColOneTurn);
                    uint32_t nStart =
                        cb * static_cast<uint32_t>(maxWeightColOneTurn);
                    uint32_t floorDirectK = DIRECT_K;
                    uint32_t floorDirectPasses = DIRECT_PASSES;
#endif
                    uint16_t nCur = static_cast<uint16_t>(n);
                    colBatches++;
                    for (uint32_t q = 0U; q < channelNum_; q++)
                    {
                        channels++;
                        uint32_t channelAOffset =
                            q * alignedRows * kPerPass_;
                        LocalTensor<int4b_t> channelHighA =
                            highA[channelAOffset];
                        LocalTensor<int4b_t> channelLowA =
                            lowA[channelAOffset];

                        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                        WaitFlag<HardEvent::M_MTE2>(EVENT_ID2);
#if defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_CONTIG_PIPELINE)
                        LoadWeightDirectToL0BK128Contiguous(
                            contiguousWeightByteOffset, n,
                            pipelineBPing);
                        contiguousWeightByteOffset +=
                            static_cast<uint64_t>(DIRECT_K) * n / 2U;
#elif defined(GMM_FLOOR_SINGLE_B2_K128_COMPOSITE)
                        LoadWeightDirectK128FullNToL0B(
                            q, groupIdx, 0U, pipelineBPing);
#elif defined(GMM_FLOOR_WIDE_K64_COMPOSITE)
                        if (adaptiveWide)
                        {
#if defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_RADIX7_MIN_PAYLOAD_PIPELINE)
                            LoadWeightDirectK64ToL0BMinPayload(
                                q, nStart, groupIdx, 0U,
                                pipelineBPing);
#else
                            LoadWeightDirectK64ToL0B(
                                q, nStart, groupIdx, 0U, n,
                                pipelineBPing);
#endif
                        }
                        else
                        {
                            uint32_t currentCb = nStart /
                                static_cast<uint32_t>(
                                    maxWeightColOneTurn);
#if defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_RADIX7_MIN_PAYLOAD_PIPELINE)
                            LoadWeightDirectToL0BMinPayload(
                                q, currentCb, groupIdx, 0U, n,
                                pipelineBPing);
#else
                            LoadWeightDirectToL0B(
                                q, currentCb, groupIdx, 0U, n,
                                pipelineBPing);
#endif
                        }
#else
                        LoadWeightDirectToL0B(
                            q, cb, groupIdx, 0U, n,
                            pipelineBPing);
#endif
                        SetFlag<HardEvent::MTE2_M>(EVENT_ID2);
#if defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_CONTIG_PIPELINE)
                        primaryCommands++;
#elif defined(GMM_FLOOR_SINGLE_B2_K128_COMPOSITE)
                        primaryCommands++;
#elif defined(GMM_FLOOR_WIDE_K64_COMPOSITE)
                        primaryCommands += adaptiveWide
                            ? 1U : DirectB2K128LoadCommandCount(n);
#else
                        primaryCommands +=
                            DirectB2K128LoadCommandCount(n);
#endif
#if defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_RADIX7_MIN_PAYLOAD_PIPELINE)
                        primaryBytes +=
                            static_cast<uint64_t>(
                                adaptiveWide
                                    ? 1U
                                    : DirectB2K128LoadCommandCount(n)) *
                            INT8_PER_FRAC_MSD;
#else
                        primaryBytes +=
                            static_cast<uint64_t>(floorDirectK) * n / 2U;
#endif

#if defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_CONTIG_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_PHASEX_CUBE_K128_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_RADIX7_PIPELINE) || \
    defined(GMM_FLOOR_WIDE_K64_COMPOSITE) || \
    defined(GMM_FLOOR_SINGLE_B2_K128_COMPOSITE)
                        // Queue the scale load behind pass-0 weight traffic.
                        // Cube can consume pass 0 while MTE2 completes this
                        // compulsory read; the buffer is drained after Cube.
                        uint64_t scaleOffset =
                            static_cast<uint64_t>(groupIdx) *
                                channelNum_ * weightCol_ +
                            static_cast<uint64_t>(q) * weightCol_ +
                            nStart;
#if defined(GMM_FLOOR_WIDE_K64_COMPOSITE)
                        DataCopy<uint64_t>(adaptiveScale,
#else
                        DataCopy<uint64_t>(scaleInt64LT_,
#endif
                            scaleGm[scaleOffset], n);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
                        secondaryCommands++;
                        secondaryBytes +=
                            static_cast<uint64_t>(n) * sizeof(uint64_t);
#endif

                        for (uint32_t pass = 0U;
                             pass < floorDirectPasses; pass++)
                        {
#if defined(GMM_FLOOR_SINGLE_B2_K128_COMPOSITE)
                            bool ping = true;
                            event_t eventId = EVENT_ID2;
                            LocalTensor<int4b_t> weightB = pipelineB;
#else
                            bool ping = (pass & 1U) == 0U;
                            event_t eventId =
                                ping ? EVENT_ID2 : EVENT_ID3;
                            LocalTensor<int4b_t> weightB =
                                ping ? pipelineBPing : pipelineBPong;
#endif
                            WaitFlag<HardEvent::MTE2_M>(eventId);

#if !defined(GMM_FLOOR_SINGLE_B2_K128_COMPOSITE)
                            if (pass + 1U < floorDirectPasses)
                            {
                                bool nextPing =
                                    ((pass + 1U) & 1U) == 0U;
                                event_t nextEventId =
                                    nextPing ? EVENT_ID2 : EVENT_ID3;
                                LocalTensor<int4b_t> nextWeightB =
                                    nextPing
                                        ? pipelineBPing : pipelineBPong;
                                WaitFlag<HardEvent::M_MTE2>(nextEventId);
#if defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_CONTIG_PIPELINE)
                                LoadWeightDirectToL0BK128Contiguous(
                                    contiguousWeightByteOffset, n,
                                    nextWeightB);
                                contiguousWeightByteOffset +=
                                    static_cast<uint64_t>(DIRECT_K) *
                                    n / 2U;
#elif defined(GMM_FLOOR_SINGLE_B2_K128_COMPOSITE)
                                // The single full-B2 bank cannot be filled
                                // until M returns ownership after the current
                                // K128 pass. Its load is issued below the
                                // current MMAD block.
#elif defined(GMM_FLOOR_WIDE_K64_COMPOSITE)
                                if (adaptiveWide)
                                {
#if defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_RADIX7_MIN_PAYLOAD_PIPELINE)
                                    LoadWeightDirectK64ToL0BMinPayload(
                                        q, nStart, groupIdx,
                                        pass + 1U, nextWeightB);
#else
                                    LoadWeightDirectK64ToL0B(
                                        q, nStart, groupIdx,
                                        pass + 1U, n,
                                        nextWeightB);
#endif
                                }
                                else
                                {
                                    uint32_t currentCb = nStart /
                                        static_cast<uint32_t>(
                                            maxWeightColOneTurn);
#if defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_RADIX7_MIN_PAYLOAD_PIPELINE)
                                    LoadWeightDirectToL0BMinPayload(
                                        q, currentCb, groupIdx,
                                        pass + 1U, n, nextWeightB);
#else
                                    LoadWeightDirectToL0B(
                                        q, currentCb, groupIdx,
                                        pass + 1U, n,
                                        nextWeightB);
#endif
                                }
#else
                                LoadWeightDirectToL0B(
                                    q, cb, groupIdx, pass + 1U, n,
                                    nextWeightB);
#endif
                                SetFlag<HardEvent::MTE2_M>(nextEventId);
#if defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_CONTIG_PIPELINE)
                                primaryCommands++;
#elif defined(GMM_FLOOR_SINGLE_B2_K128_COMPOSITE)
                                // Counted when the serial refill is issued.
#elif defined(GMM_FLOOR_WIDE_K64_COMPOSITE)
                                primaryCommands += adaptiveWide
                                    ? 1U
                                    : DirectB2K128LoadCommandCount(n);
#else
                                primaryCommands +=
                                    DirectB2K128LoadCommandCount(n);
#endif
#if !defined(GMM_FLOOR_SINGLE_B2_K128_COMPOSITE)
#if defined(GMM_FLOOR_TOTAL_GM_CUBE_K64_N1024_RADIX7_MIN_PAYLOAD_PIPELINE)
                                primaryBytes +=
                                    static_cast<uint64_t>(
                                        adaptiveWide
                                            ? 1U
                                            : DirectB2K128LoadCommandCount(
                                                  n)) *
                                    INT8_PER_FRAC_MSD;
#else
                                primaryBytes +=
                                    static_cast<uint64_t>(floorDirectK) *
                                    n / 2U;
#endif
#endif
                            }
#endif

                            uint32_t passAOffset =
                                pass * alignedRows * floorDirectK;
                            LocalTensor<int4b_t> passHighA =
                                channelHighA[passAOffset];
                            LocalTensor<int4b_t> passLowA =
                                channelLowA[passAOffset];
                            LocalTensor<int4b_t> passOnesA =
                                onesA[passAOffset];
                            bool initialize = pass == 0U;
#if defined(GMM_FLOOR_TOTAL_GM_CUBE_M32_STACKED_K64_N1024_RADIX7_PIPELINE)
                            // Command-topology oracle only. The first M32 A
                            // image models [H;L], while the second models
                            // [0;-7] and accumulates into the same complete
                            // M32 C image. Contents are intentionally
                            // arbitrary; geometry and engine ownership are
                            // the measured quantities.
                            constexpr uint16_t floorStackedM = 32U;
                            mad_s4(
                                (__cc__ int *)highC.GetPhyAddr(),
                                reinterpret_cast<__ca__ void *>(
                                    passHighA.GetPhyAddr()),
                                reinterpret_cast<__cb__ void *>(
                                    weightB.GetPhyAddr()),
                                floorStackedM,
                                static_cast<uint16_t>(floorDirectK),
                                nCur, 0, false,
                                initialize, initialize);
                            mad_s4(
                                (__cc__ int *)highC.GetPhyAddr(),
                                reinterpret_cast<__ca__ void *>(
                                    passOnesA.GetPhyAddr()),
                                reinterpret_cast<__cb__ void *>(
                                    weightB.GetPhyAddr()),
                                floorStackedM,
                                static_cast<uint16_t>(floorDirectK),
                                nCur, 0, false, false, false);
#else
                            mad_s4(
                                (__cc__ int *)highC.GetPhyAddr(),
                                reinterpret_cast<__ca__ void *>(
                                    passHighA.GetPhyAddr()),
                                reinterpret_cast<__cb__ void *>(
                                    weightB.GetPhyAddr()),
                                m, static_cast<uint16_t>(floorDirectK),
                                nCur, 0, false,
                                initialize, initialize);
                            mad_s4(
                                (__cc__ int *)lowC.GetPhyAddr(),
                                reinterpret_cast<__ca__ void *>(
                                    passLowA.GetPhyAddr()),
                                reinterpret_cast<__cb__ void *>(
                                    weightB.GetPhyAddr()),
                                m, static_cast<uint16_t>(floorDirectK),
                                nCur, 0, false,
                                initialize, initialize);
                            mad_s4(
                                (__cc__ int *)lowC.GetPhyAddr(),
                                reinterpret_cast<__ca__ void *>(
                                    passOnesA.GetPhyAddr()),
                                reinterpret_cast<__cb__ void *>(
                                    weightB.GetPhyAddr()),
                                m, static_cast<uint16_t>(floorDirectK),
                                nCur, 0, false, false, false);
#if !defined(GMM_FLOOR_RADIX7_COMPOSITE)
                            mad_s4(
                                (__cc__ int *)lowC.GetPhyAddr(),
                                reinterpret_cast<__ca__ void *>(
                                    passOnesA.GetPhyAddr()),
                                reinterpret_cast<__cb__ void *>(
                                    weightB.GetPhyAddr()),
                                m, static_cast<uint16_t>(floorDirectK),
                                nCur, 0, false, false, false);
#endif
#endif
#if defined(GMM_FLOOR_WEIGHT_CUBE_K128_PIPELINE)
                            // In mode 11 the secondary command field denotes
                            // Cube commands. Composite modes reserve it for
                            // non-weight compulsory GM commands so their
                            // counters match GMM_FLOOR_TOTAL_GM.
                            secondaryCommands += 4ULL;
#endif
                            workUnits +=
#if defined(GMM_FLOOR_TOTAL_GM_CUBE_M32_STACKED_K64_N1024_RADIX7_PIPELINE)
                                32ULL * floorDirectK * n *
                                floorCubeComponentsPerPass;
#else
                                static_cast<uint64_t>(m) * floorDirectK *
                                n * floorCubeComponentsPerPass;
#endif

#if defined(GMM_FLOOR_SINGLE_B2_K128_COMPOSITE)
                            SetFlag<HardEvent::M_MTE2>(EVENT_ID2);
                            if (pass + 1U < floorDirectPasses)
                            {
                                WaitFlag<HardEvent::M_MTE2>(EVENT_ID2);
                                LoadWeightDirectK128FullNToL0B(
                                    q, groupIdx, pass + 1U, pipelineB);
                                SetFlag<HardEvent::MTE2_M>(EVENT_ID2);
                                primaryCommands++;
                                primaryBytes +=
                                    static_cast<uint64_t>(DIRECT_K) *
                                    n / 2U;
                            }
#else
                            SetFlag<HardEvent::M_MTE2>(eventId);
#endif
                        }

#if defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_CONTIG_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_PHASEX_CUBE_K128_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_RADIX7_PIPELINE) || \
    defined(GMM_FLOOR_WIDE_K64_COMPOSITE) || \
    defined(GMM_FLOOR_SINGLE_B2_K128_COMPOSITE)
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
#endif

                        SetFlag<HardEvent::M_FIX>(EVENT_ID3);
                        WaitFlag<HardEvent::M_FIX>(EVENT_ID3);
                        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                    }

#if defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_CONTIG_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_PHASEX_CUBE_K128_PIPELINE) || \
    defined(GMM_FLOOR_TOTAL_GM_CUBE_RADIX7_PIPELINE) || \
    defined(GMM_FLOOR_WIDE_K64_COMPOSITE) || \
    defined(GMM_FLOOR_SINGLE_B2_K128_COMPOSITE)
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    DataCopyParams outputParams = {
                        static_cast<uint16_t>(curTokenNum),
                        static_cast<uint16_t>(n / 16U), 0U,
                        static_cast<uint16_t>(
                            (weightCol_ - n) / 16U)};
                    DataCopy(
                        yGm[tokenOffset * weightCol_ +
                            nStart],
                        pipelineOutputSrc, outputParams);
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
                    secondaryCommands++;
                    secondaryBytes +=
                        static_cast<uint64_t>(curTokenNum) * n *
                        sizeof(half);
#endif
                }
#if defined(GMM_FLOOR_REAL_PHASEX_COMPOSITE)
                // All colbatches for this tile have consumed the resident
                // activation image; the next tile may now replace L0A.
                SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
#endif
            }
            passedTokenNum += expertTokenNum;
        }

        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::M_MTE2>(EVENT_ID3);
#if defined(GMM_FLOOR_REAL_PHASEX_COMPOSITE)
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
#endif
#elif defined(GMM_FLOOR_CUBE_K128)
        mode = 4U;
        LocalTensor<int4b_t> l0aBase = l0aBuf_.Get<int4b_t>();
        LocalTensor<int4b_t> l0bBase = l0bBuf_.Get<int4b_t>();
        LocalTensor<int32_t> l0cBase = l0cBuf_.Get<int32_t>();
        int64_t passedTokenNum = 0;
        for (uint32_t groupIdx = 0U; groupIdx < groupNum_; groupIdx++)
        {
            int64_t expertTokenNum = static_cast<int64_t>(
                groupTokensGm.GetValue(groupIdx));
            if (expertTokenNum <= 0)
                continue;
            int64_t iterTimes =
                (expertTokenNum + maxOneTurnToken - 1) /
                maxOneTurnToken;
            int64_t tailTokenNum = expertTokenNum -
                maxOneTurnToken * (iterTimes - 1);
            for (int64_t iter = 0; iter < iterTimes; iter++)
            {
                uint32_t curTokenNum = static_cast<uint32_t>(
                    iter < iterTimes - 1
                        ? maxOneTurnToken : tailTokenNum);
                uint32_t alignedRows = AlignUp(
                    curTokenNum, ROWS_FOR_MMAD_MSD);
                uint16_t m = static_cast<uint16_t>(alignedRows);
                uint32_t planeElems = alignedRows * xCol_;
                LocalTensor<int4b_t> highA = l0aBase;
                LocalTensor<int4b_t> lowA = l0aBase[planeElems];
                LocalTensor<int4b_t> onesA = l0aBase[planeElems * 2U];
                uint32_t cRegion =
                    alignedRows * maxWeightColOneTurn;
                LocalTensor<int32_t> highC = l0cBase;
                LocalTensor<int32_t> lowC = l0cBase[cRegion];
                tiles++;
                logicalTokens += curTokenNum;
                for (uint32_t cb = 0U; cb < totalColBatch; cb++)
                {
                    uint32_t n = cb + 1U < totalColBatch
                        ? static_cast<uint32_t>(maxWeightColOneTurn)
                        : weightCol_ - cb *
                            static_cast<uint32_t>(maxWeightColOneTurn);
                    colBatches++;
                    for (uint32_t q = 0U; q < channelNum_; q++)
                    {
                        channels++;
                        for (uint32_t pass = 0U;
                             pass < DIRECT_PASSES; pass++)
                        {
                            uint32_t aOffset =
                                pass * alignedRows * DIRECT_K;
                            LocalTensor<int4b_t> weightB =
                                (pass & 1U) == 0U
                                    ? l0bBase
                                    : l0bBase[DIRECT_BANK_ELEMS];
                            bool initialize = pass == 0U;
                            mad_s4(
                                (__cc__ int *)highC.GetPhyAddr(),
                                reinterpret_cast<__ca__ void *>(
                                    highA[aOffset].GetPhyAddr()),
                                reinterpret_cast<__cb__ void *>(
                                    weightB.GetPhyAddr()),
                                m, static_cast<uint16_t>(DIRECT_K),
                                static_cast<uint16_t>(n), 0, false,
                                initialize, initialize);
                            mad_s4(
                                (__cc__ int *)lowC.GetPhyAddr(),
                                reinterpret_cast<__ca__ void *>(
                                    lowA[aOffset].GetPhyAddr()),
                                reinterpret_cast<__cb__ void *>(
                                    weightB.GetPhyAddr()),
                                m, static_cast<uint16_t>(DIRECT_K),
                                static_cast<uint16_t>(n), 0, false,
                                initialize, initialize);
                            mad_s4(
                                (__cc__ int *)lowC.GetPhyAddr(),
                                reinterpret_cast<__ca__ void *>(
                                    onesA[aOffset].GetPhyAddr()),
                                reinterpret_cast<__cb__ void *>(
                                    weightB.GetPhyAddr()),
                                m, static_cast<uint16_t>(DIRECT_K),
                                static_cast<uint16_t>(n), 0, false,
                                false, false);
                            mad_s4(
                                (__cc__ int *)lowC.GetPhyAddr(),
                                reinterpret_cast<__ca__ void *>(
                                    onesA[aOffset].GetPhyAddr()),
                                reinterpret_cast<__cb__ void *>(
                                    weightB.GetPhyAddr()),
                                m, static_cast<uint16_t>(DIRECT_K),
                                static_cast<uint16_t>(n), 0, false,
                                false, false);
                            primaryCommands += 4ULL;
                            workUnits +=
                                static_cast<uint64_t>(m) * DIRECT_K *
                                n * 4ULL;
                        }
                        SetFlag<HardEvent::M_FIX>(EVENT_ID3);
                        WaitFlag<HardEvent::M_FIX>(EVENT_ID3);
                        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                    }
                }
            }
            passedTokenNum += expertTokenNum;
        }
        (void)passedTokenNum;
#elif defined(GMM_FLOOR_PHASEX)
        mode = 5U;
        uint32_t maxAlignedRows = AlignUp(
            static_cast<uint32_t>(maxOneTurnToken),
            ROWS_FOR_MMAD_MSD);
        LocalTensor<int16_t> mask16 =
            maskLT_.ReinterpretCast<int16_t>();
        Duplicate<int16_t>(
            mask16, static_cast<int16_t>(0x0F0F),
            maxAlignedRows * phaseXK_ / 2U);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        int64_t passedTokenNum = 0;
        for (uint32_t groupIdx = 0U; groupIdx < groupNum_; groupIdx++)
        {
            int64_t expertTokenNum = static_cast<int64_t>(
                groupTokensGm.GetValue(groupIdx));
            if (expertTokenNum <= 0)
                continue;
            int64_t iterTimes =
                (expertTokenNum + maxOneTurnToken - 1) /
                maxOneTurnToken;
            int64_t tailTokenNum = expertTokenNum -
                maxOneTurnToken * (iterTimes - 1);
            for (int64_t iter = 0; iter < iterTimes; iter++)
            {
                uint32_t rows = static_cast<uint32_t>(
                    iter < iterTimes - 1
                        ? maxOneTurnToken : tailTokenNum);
                uint32_t alignedRows = AlignUp(
                    rows, ROWS_FOR_MMAD_MSD);
                int64_t tokenOffset = passedTokenNum +
                    iter * maxOneTurnToken;
                LocalTensor<int8_t> highL1 =
                    xHighL1_.Get<int8_t>();
#if !defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL)
                LocalTensor<int8_t> lowL1 =
                    xLowL1_.Get<int8_t>();
#endif
                DataCopy(transLT_,
                    xGm[static_cast<uint64_t>(tokenOffset) * xCol_],
                    {static_cast<uint16_t>(rows),
                     static_cast<uint16_t>(
                         xCol_ / INT8_PER_BLOCK_MSD), 0, 0});
                SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);

#if defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL)
                uint32_t packedRowStride = xCol_;
#else
                uint32_t packedRowStride = xCol_ / 2U;
#endif
                uint32_t pairedChannels = channelNum_ & ~1U;
                for (uint32_t firstQ = 0U;
                     firstQ < pairedChannels; firstQ += 2U)
                {
                    uint32_t sourceOffset = firstQ * kPerPass_;
                    uint32_t packedOffset = sourceOffset / 2U;
#if defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL)
                    DecomposeXInt8ThreePlanePairStackCombined(
                        transLT_[sourceOffset], rows, trans2LT_,
                        xCol_, packedRowStride, packedOffset);
#else
                    DecomposeXInt8ThreePlanePairStack(
                        transLT_[sourceOffset], rows,
                        trans2LT_[packedOffset],
                        trans3LT_[packedOffset],
                        xCol_, packedRowStride);
#endif
                }
                if (pairedChannels != channelNum_)
                {
                    uint32_t tailSourceOffset =
                        pairedChannels * kPerPass_;
                    uint32_t tailPackedOffset =
                        tailSourceOffset / 2U;
#if defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL)
                    DecomposeXInt8ThreePlaneSingleStack(
                        transLT_[tailSourceOffset], rows,
                        trans2LT_[tailPackedOffset],
                        trans2LT_[xCol_ / 2U + tailPackedOffset],
                        xCol_, packedRowStride);
#else
                    DecomposeXInt8ThreePlaneSingleStack(
                        transLT_[tailSourceOffset], rows,
                        trans2LT_[tailPackedOffset],
                        trans3LT_[tailPackedOffset],
                        xCol_, packedRowStride);
#endif
                }

                if (alignedRows > rows)
                {
#if defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL)
                    LocalTensor<int16_t> highLow16 =
                        trans2LT_.ReinterpretCast<int16_t>();
                    uint32_t planeI16 = xCol_ / 4U;
                    uint32_t rowI16 = xCol_ / 2U;
#else
                    LocalTensor<int16_t> high16 =
                        trans2LT_.ReinterpretCast<int16_t>();
                    LocalTensor<int16_t> low16 =
                        trans3LT_.ReinterpretCast<int16_t>();
                    uint32_t rowI16 = xCol_ / 4U;
#endif
                    for (uint32_t row = rows;
                         row < alignedRows; row++)
                    {
#if defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL)
                        Duplicate<int16_t>(
                            highLow16[row * rowI16], 0, planeI16);
                        Duplicate<int16_t>(
                            highLow16[row * rowI16 + planeI16],
                            PHASE_X_PACKED_PAD_MSD, planeI16);
#else
                        Duplicate<int16_t>(
                            high16[row * rowI16], 0, rowI16);
                        Duplicate<int16_t>(
                            low16[row * rowI16],
                            PHASE_X_PACKED_PAD_MSD, rowI16);
#endif
                    }
                    PipeBarrier<PIPE_V>();
                }

                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
#if defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL)
                uint32_t planeBytes = alignedRows * xCol_ / 2U;
                DataCopyParams scatter = {
                    static_cast<uint16_t>(
                        xCol_ / 2U / INT8_PER_BLOCK_MSD),
                    1U, 0U,
                    static_cast<uint16_t>(ROWS_FOR_MMAD_MSD - 1U)};
                for (uint32_t row = 0U; row < alignedRows; row++)
                {
                    DataCopy(highL1[row * INT8_PER_BLOCK_MSD],
                        trans2LT_[row * xCol_], scatter);
                    DataCopy(
                        highL1[planeBytes +
                            row * INT8_PER_BLOCK_MSD],
                        trans2LT_[row * xCol_ + xCol_ / 2U],
                        scatter);
                }
#else
                CopyXToL1ZZ(trans2LT_, highL1,
                    alignedRows, alignedRows, 0U, xCol_, xCol_);
                CopyXToL1ZZ(trans3LT_, lowL1,
                    alignedRows, alignedRows, 0U, xCol_, xCol_);
#endif
                SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
                SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                LocalTensor<int4b_t> l0a =
                    l0aBuf_.Get<int4b_t>();
                uint32_t planeElems = alignedRows * xCol_;
#if defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL) && \
    defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL_ONE_MTE1)
                LoadFullQ8CombinedToL0A(highL1, alignedRows, l0a);
#elif defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL)
                LoadFullQ8PlaneToL0A(highL1, alignedRows, l0a);
                LoadFullQ8PlaneToL0A(
                    highL1[alignedRows * xCol_ / 2U],
                    alignedRows, l0a[planeElems]);
#else
                LoadFullQ8PlaneToL0A(highL1, alignedRows, l0a);
                LoadFullQ8PlaneToL0A(
                    lowL1, alignedRows, l0a[planeElems]);
#endif
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                tiles++;
                logicalTokens += rows;
                primaryCommands++;
                primaryBytes +=
                    static_cast<uint64_t>(rows) * xCol_;
                secondaryBytes +=
                    static_cast<uint64_t>(alignedRows) * xCol_ * 2ULL;
#if defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL) && \
    defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL_ONE_MTE1)
                secondaryCommands +=
                    static_cast<uint64_t>(alignedRows) * 2ULL + 1ULL;
#elif defined(GMM_PORT_PHASEX_FULL_Q8_COMBINED_HL)
                secondaryCommands +=
                    static_cast<uint64_t>(alignedRows) * 2ULL + 2ULL;
#else
                secondaryCommands += 4ULL;
#endif
                workUnits +=
                    static_cast<uint64_t>(rows) * channelNum_ * kPerPass_;
            }
            passedTokenNum += expertTokenNum;
        }
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
#elif defined(GMM_FLOOR_EPILOGUE)
        mode = 6U;
        SetFixpipeNz2ndFlag(1, 0, 0);
        SetFlag<HardEvent::V_M>(EVENT_ID1);
        LocalTensor<int32_t> l0cBase = l0cBuf_.Get<int32_t>();
        LocalTensor<half> outputSrc =
            tmpInt32LT_.ReinterpretCast<half>();
        int64_t passedTokenNum = 0;
        for (uint32_t groupIdx = 0U; groupIdx < groupNum_; groupIdx++)
        {
            int64_t expertTokenNum = static_cast<int64_t>(
                groupTokensGm.GetValue(groupIdx));
            if (expertTokenNum <= 0)
                continue;
            int64_t iterTimes =
                (expertTokenNum + maxOneTurnToken - 1) /
                maxOneTurnToken;
            int64_t tailTokenNum = expertTokenNum -
                maxOneTurnToken * (iterTimes - 1);
            for (int64_t iter = 0; iter < iterTimes; iter++)
            {
                uint32_t rows = static_cast<uint32_t>(
                    iter < iterTimes - 1
                        ? maxOneTurnToken : tailTokenNum);
                uint32_t alignedRows = AlignUp(
                    rows, ROWS_FOR_MMAD_MSD);
                int64_t tokenOffset = passedTokenNum +
                    iter * maxOneTurnToken;
                Duplicate<half>(perTokenScaleLT_,
                    static_cast<half>(static_cast<int>(1)), rows);
                PipeBarrier<PIPE_V>();
                tiles++;
                logicalTokens += rows;
                for (uint32_t cb = 0U; cb < totalColBatch; cb++)
                {
                    uint32_t n = cb + 1U < totalColBatch
                        ? static_cast<uint32_t>(maxWeightColOneTurn)
                        : weightCol_ - cb *
                            static_cast<uint32_t>(maxWeightColOneTurn);
                    uint32_t cRegion =
                        alignedRows * maxWeightColOneTurn;
                    LocalTensor<int32_t> highC = l0cBase;
                    LocalTensor<int32_t> lowC = l0cBase[cRegion];
                    Duplicate<float>(activeScaleFp32LT_, 1.0f, n);
                    PipeBarrier<PIPE_V>();
                    colBatches++;
                    for (uint32_t q = 0U; q < channelNum_; q++)
                    {
                        DequantAndAccumulateScalarFp16(
                            rows, alignedRows, n, q == 0U,
                            q + 1U == channelNum_, tokenOffset,
                            highC, lowC);
                        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                        channels++;
                        primaryCommands += 2ULL;
                        workUnits +=
                            static_cast<uint64_t>(rows) * n;
                    }
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    DataCopyParams outputParams = {
                        static_cast<uint16_t>(rows),
                        static_cast<uint16_t>(n / 16U), 0U,
                        static_cast<uint16_t>((weightCol_ - n) / 16U)};
                    DataCopy(
                        yGm[tokenOffset * weightCol_ +
                            cb * maxWeightColOneTurn],
                        outputSrc, outputParams);
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
                    secondaryCommands++;
                    secondaryBytes +=
                        static_cast<uint64_t>(rows) * n * sizeof(half);
                }
            }
            passedTokenNum += expertTokenNum;
        }
        WaitFlag<HardEvent::V_M>(EVENT_ID1);
#endif

        uint64_t elapsed = ReadGmmProfileCounter() - start;
        WriteFloorReport(
            mode, elapsed, tiles, colBatches, channels,
            primaryCommands, primaryBytes, logicalTokens,
            secondaryCommands, secondaryBytes, workUnits);
    }
#endif

    // ============================================================
    // FixpipeToVector — Ascend310B has no direct FIX_V event, so order the
    // vector consumer through M.
    // ============================================================
    template <bool isZN>
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL) || \
    defined(GMM_STAGE_TRACE_ONE_TILE)
    __aicore__ inline void GMMA8W4MSDCompute<isZN>::FixpipeToVector(
        uint32_t component)
#else
    __aicore__ inline void GMMA8W4MSDCompute<isZN>::FixpipeToVector()
#endif
    {
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
        uint64_t waitStart = ReadGmmProfileCounter();
#endif
        SetFlag<HardEvent::FIX_M>(EVENT_ID1);
#if defined(GMM_STAGE_PROFILE_FIXPIPE_RELAY_SPLIT)
        uint64_t fixToMStart = ReadGmmProfileCounter();
#endif
        WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
#if defined(GMM_STAGE_PROFILE_FIXPIPE_RELAY_SPLIT)
        uint64_t fixToMWait =
            ReadGmmProfileCounter() - fixToMStart;
#endif
        SetFlag<HardEvent::M_V>(EVENT_ID0);
#if defined(GMM_STAGE_PROFILE_FIXPIPE_RELAY_SPLIT)
        uint64_t mToVStart = ReadGmmProfileCounter();
#endif
        WaitFlag<HardEvent::M_V>(EVENT_ID0);
#if defined(GMM_STAGE_PROFILE_FIXPIPE_RELAY_SPLIT)
        uint64_t mToVWait =
            ReadGmmProfileCounter() - mToVStart;
#endif
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
        uint32_t index = component < 3U ? component : 2U;
        uint64_t waitTicks =
            ReadGmmProfileCounter() - waitStart;
        profileEdgeFixpipeWait_[index] += waitTicks;
#if defined(GMM_STAGE_PROFILE_FIXPIPE_BY_M)
        if (index < 2U)
        {
            uint32_t bin = profileEdgeCurrentMBin_ < EDGE_M_BINS
                ? profileEdgeCurrentMBin_ : EDGE_M_BINS - 1U;
            profileEdgeFixpipeWaitByM_[index][bin] += waitTicks;
            if (waitTicks >
                profileEdgeFixpipeWaitMaxByM_[index][bin])
                profileEdgeFixpipeWaitMaxByM_[index][bin] =
                    waitTicks;
#if defined(GMM_STAGE_PROFILE_FIXPIPE_RELAY_SPLIT)
            if (index == 0U)
            {
                profileEdgeHighFixToMWaitByM_[bin] += fixToMWait;
                profileEdgeHighMToVWaitByM_[bin] += mToVWait;
                if (fixToMWait >
                    profileEdgeHighFixToMWaitMaxByM_[bin])
                    profileEdgeHighFixToMWaitMaxByM_[bin] =
                        fixToMWait;
                if (mToVWait >
                    profileEdgeHighMToVWaitMaxByM_[bin])
                    profileEdgeHighMToVWaitMaxByM_[bin] =
                        mToVWait;
            }
#endif
        }
#endif
#endif
#if defined(GMM_STAGE_TRACE_ONE_TILE)
        if (component == 0U)
            TraceStamp(traceActiveRecord_, 11U);
        else if (component == 1U)
            TraceStamp(traceActiveRecord_, 12U);
#endif
    }

    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::ReleaseRawFromVector()
    {
        SetFlag<HardEvent::V_M>(EVENT_ID1);
    }

    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::SignalScaleCompactVs()
    {
    }

    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::WaitScaleCompactVs()
    {
    }

    // CompactScaleFp32To — extract fp32 low halves from packed uint64 scales.
    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::CompactScaleFp32To(
        uint32_t curColCount,
        LocalTensor<uint64_t> packedScale,
        LocalTensor<float> compactScale)
    {
        LocalTensor<float> scalePacked =
            packedScale.ReinterpretCast<float>();
        // Each int64 scale is two B32 lanes:
        //   [scale.low32, sign-extension/unused high32].
        // A B32 deinterleave loads two vector registers and returns the even
        // and odd halves.  Storing only the even register therefore performs
        // the complete compaction without a Gather predicate or offset table.
        __ubuf__ uint32_t *dstAddr =
            reinterpret_cast<__ubuf__ uint32_t *>(
                compactScale.GetPhyAddr());
        __ubuf__ uint32_t *srcAddr =
            reinterpret_cast<__ubuf__ uint32_t *>(
                scalePacked.GetPhyAddr());
        constexpr uint32_t B32_PER_VREG =
            AscendC::VECTOR_REG_WIDTH / sizeof(uint32_t);
        uint32_t remaining = curColCount;
        uint16_t repeatTimes = static_cast<uint16_t>(
            (curColCount + B32_PER_VREG - 1U) /
            B32_PER_VREG);
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<uint32_t> evenReg;
            MicroAPI::RegTensor<uint32_t> oddReg;
            // The dav-l300 implementation of the dual DINTLV helper lowers
            // to vdintlv(dst0, dst1, dst0, dst1).  Keep its sources and
            // destinations distinct to remove that four-operand alias.
            MicroAPI::RegTensor<uint32_t> firstSrcReg;
            MicroAPI::RegTensor<uint32_t> secondSrcReg;
            MicroAPI::MaskReg validMask;
            for (uint16_t repeat = 0; repeat < repeatTimes;
                 repeat++)
            {
                validMask =
                    MicroAPI::UpdateMask<uint32_t>(remaining);
                uint32_t srcOffset =
                    static_cast<uint32_t>(repeat) *
                    2U * B32_PER_VREG;
                MicroAPI::DataCopy<
                    uint32_t,
                    MicroAPI::LoadDist::DIST_NORM>(
                    firstSrcReg, srcAddr + srcOffset);
                MicroAPI::DataCopy<
                    uint32_t,
                    MicroAPI::LoadDist::DIST_NORM>(
                    secondSrcReg,
                    srcAddr + srcOffset + B32_PER_VREG);
                MicroAPI::DeInterleave<uint32_t>(
                    evenReg, oddReg,
                    firstSrcReg, secondSrcReg);
                MicroAPI::DataCopy(
                    dstAddr +
                        static_cast<uint32_t>(repeat) *
                            B32_PER_VREG,
                    evenReg, validMask);
            }
        }

        PipeBarrier<PIPE_V>();
    }

    // Compact packed [scale, unused] B32 pairs without crossing vector
    // producer families.  Each 64-lane source repeat produces 32 adjacent
    // FP32 scales in a separate destination buffer.  The packed scale ABI
    // supplies a zero unused lane, so scale + 0.0f preserves the FP32 value.
    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::CompactScalePairReduceFp32To(
        uint32_t curColCount,
        LocalTensor<uint64_t> packedScale,
        LocalTensor<float> compactScale)
    {
        constexpr uint32_t PAIR_REDUCE_MASK = 64U;
        constexpr uint32_t COMPACT_PER_REPEAT =
            PAIR_REDUCE_MASK / 2U;
        constexpr uint8_t DST_BLOCK_STRIDE = 1U;
        constexpr uint8_t SRC_BLOCK_STRIDE = 1U;
        constexpr uint8_t SRC_REPEAT_STRIDE = 8U;

        LocalTensor<float> packedFloat =
            packedScale.ReinterpretCast<float>();
        uint32_t packedFloatCount = curColCount * 2U;
        uint32_t fullRepeats =
            packedFloatCount / PAIR_REDUCE_MASK;
        uint32_t tailCount =
            packedFloatCount % PAIR_REDUCE_MASK;

        if (fullRepeats > 0U)
        {
            PairReduceSum<float>(
                compactScale, packedFloat,
                static_cast<int32_t>(fullRepeats),
                static_cast<int32_t>(PAIR_REDUCE_MASK),
                DST_BLOCK_STRIDE, SRC_BLOCK_STRIDE,
                SRC_REPEAT_STRIDE);
        }
        if (tailCount > 0U)
        {
            uint32_t srcOffset =
                fullRepeats * PAIR_REDUCE_MASK;
            uint32_t dstOffset =
                fullRepeats * COMPACT_PER_REPEAT;
            PairReduceSum<float>(
                compactScale[dstOffset], packedFloat[srcOffset],
                1, static_cast<int32_t>(tailCount),
                DST_BLOCK_STRIDE, SRC_BLOCK_STRIDE,
                SRC_REPEAT_STRIDE);
        }
        PipeBarrier<PIPE_V>();
        // Scalar Fixpipe emits Ch/16 and corrected Cl/256.  Restore the
        // channel scale by the inverse power of two so that
        //   (Ch/16 + Cl/256) * (scale*256)
        // is exactly the intended 16*Ch + Cl reconstruction before FP16
        // rounding.  Keep this work behind the pair's existing V_S publish.
        Muls<float>(
            compactScale, compactScale,
            256.0f, curColCount);
        PipeBarrier<PIPE_V>();
    }

    // Compact two adjacent quantization-channel scale tiles. The active
    // production schedule invokes CompactScalePairReduceFp32To directly and
    // relies on legacy V-pipe program order.
    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::CompactScalePairFp32(
        uint32_t curColCount,
        LocalTensor<uint64_t> firstPackedScale,
        LocalTensor<uint64_t> secondPackedScale)
    {
        // The caller has already launched secondPackedScale on MTE2. Compact
        // the first tile while that transfer runs, then consume its ready
        // event before the second tile's vector loads.
        CompactScalePairReduceFp32To(
            curColCount, firstPackedScale,
            scaleFp32LT_);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
        CompactScalePairReduceFp32To(
            curColCount, secondPackedScale,
            scaleFp32PongLT_);
        SignalScaleCompactVs();
    }

    // ============================================================
    // ScaleNzFp32 — multiply a row-major fp32 tile by its N-column scales.
    // ============================================================
    template <bool isZN>
    __aicore__ inline void GMMA8W4MSDCompute<isZN>::ScaleNzFp32(
        uint16_t mTurns, uint16_t nGroups, LocalTensor<float> data)
    {
        uint32_t rows = static_cast<uint32_t>(mTurns) * 16U;
        uint32_t cols = static_cast<uint32_t>(nGroups) * 16U;
        for (uint32_t row = 0; row < rows; row++)
        {
            uint32_t rowOffset = row * cols;
            Mul(data[rowOffset], data[rowOffset],
                activeScaleFp32LT_, cols);
        }
    }

    // ============================================================
    // CopyRawFromL0C — batch one complete NZ component into the raw
    // int32 UB tile. The caller owns the following vector operation and
    // publishes the selected raw-UB release after its last read.
    // ============================================================
    template <bool isZN>
    __aicore__ inline void GMMA8W4MSDCompute<isZN>::CopyRawFromL0C(
        uint16_t mTurns, uint16_t nGroups,
        LocalTensor<int32_t> l0c, bool releaseL0c)
    {
        WaitFlag<HardEvent::V_M>(EVENT_ID1);
        SetFlag<HardEvent::M_FIX>(EVENT_ID4);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID4);

        FixpipeParams<int32_t> fixpipeParams;
        fixpipeParams.nSize =
            static_cast<uint16_t>(nGroups * 16U);
        fixpipeParams.mSize =
            static_cast<uint16_t>(mTurns * 16U);
        // Source Z-tile stride is in C0 units. With NZ2ND enabled,
        // dstStride is the number of int32 elements in an ND row.
        fixpipeParams.srcStride = fixpipeParams.mSize;
        fixpipeParams.dstStride = fixpipeParams.nSize;
        fixpipeParams.nz2ndEnable = true;

        Fixpipe<int32_t, int32_t>(
            tmpInt32LT_, l0c, fixpipeParams);

        if (releaseL0c)
        {
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        }

        FixpipeToVector();
    }

    template <bool isZN>
    __aicore__ inline uint64_t
    GMMA8W4MSDCompute<isZN>::DeqScalarBits(float scale)
    {
        union
        {
            float f;
            uint32_t u;
        } value;
        value.f = scale;
        return static_cast<uint64_t>(value.u);
    }

#if defined(GMM_EARLY_HIGH_FIXPIPE_OVERLAP)
    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::StartHighFixpipeEarly(
        uint32_t curTokenNum, uint32_t curTokenAligned,
        uint32_t curColCount, LocalTensor<int32_t> l0cHigh)
    {
        constexpr float HIGH_DEQ_SCALE = 0.0625f;
        LocalTensor<half> highHalf =
            tmpInt32LT_.ReinterpretCast<half>();

        // Acquire the raw arena, then consume the high-only M edge queued
        // between the final high MMAD and the final low/correction MMADs.
        WaitFlag<HardEvent::V_M>(EVENT_ID1);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID2);

        FixpipeParams<int32_t> deqParams;
        deqParams.nSize = static_cast<uint16_t>(curColCount);
        deqParams.mSize = static_cast<uint16_t>(curTokenNum);
        deqParams.srcStride = static_cast<uint16_t>(curTokenAligned);
        deqParams.dstStride = deqParams.nSize;
        deqParams.nz2ndEnable = true;
        uint64_t highDeqBits = DeqScalarBits(HIGH_DEQ_SCALE);
        deqParams.quantParams = {
            QuantMode_t::DEQF16, highDeqBits};
        SetFixpipePreQuantFlag(highDeqBits);
        PipeBarrier<PIPE_FIX>();
        Fixpipe<half, int32_t>(highHalf, l0cHigh, deqParams);
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
        profileEdgeFixpipeCommands_++;
#endif
    }
#endif

    // Scalar-DEQ epilogue. The sign-free identity uses
    //   (Ch/16 + (Cl + 8*sum(W))/256) * (weightScale*256).
    // The compact scale is restored before its default V_S publication. The
    // FP16 no-V_S variant instead relies on legacy V-pipe program order.
    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::DequantAndAccumulateScalarFp16(
        uint32_t curTokenNum, uint32_t curTokenAligned,
        uint32_t curColCount,
        bool isFirstChannel, bool isFinalChannel,
        int64_t tokenGmOffset,
        LocalTensor<int32_t> l0cHigh,
        LocalTensor<int32_t> l0cLow)
    {
        constexpr float HIGH_DEQ_SCALE = 0.0625f;
        constexpr float LOW_DEQ_SCALE = 0.00390625f;
        uint32_t alignedElems =
            curTokenAligned * curColCount;
        uint32_t validElems =
            curTokenNum * curColCount;

        // One int32 raw tile has exactly enough bytes for two FP16 tiles.
        LocalTensor<half> highHalf =
            tmpInt32LT_.ReinterpretCast<half>();
        LocalTensor<half> lowHalf =
            highHalf[alignedElems];

        FixpipeParams<int32_t> deqParams;
        deqParams.nSize =
            static_cast<uint16_t>(curColCount);
        // Cube leaves L0C M16-pitched. Request just the useful rows here,
        // while retaining the physical source pitch.
        deqParams.mSize =
            static_cast<uint16_t>(curTokenNum);
        deqParams.srcStride =
            static_cast<uint16_t>(curTokenAligned);
        deqParams.dstStride = deqParams.nSize;
        deqParams.nz2ndEnable = true;

#if !defined(GMM_EARLY_HIGH_FIXPIPE_OVERLAP)
#if defined(GMM_STAGE_PROFILE_FIXPIPE_ACQUIRE_SPLIT)
        uint32_t profileHighAcquireBin =
            profileEdgeCurrentMBin_ < EDGE_M_BINS
                ? profileEdgeCurrentMBin_ : EDGE_M_BINS - 1U;
        uint64_t profileHighRawVToMStart =
            ReadGmmProfileCounter();
#endif
        WaitFlag<HardEvent::V_M>(EVENT_ID1);
#if defined(GMM_STAGE_PROFILE_FIXPIPE_ACQUIRE_SPLIT)
        uint64_t profileHighRawVToMWait =
            ReadGmmProfileCounter() - profileHighRawVToMStart;
        profileEdgeHighRawVToMWaitByM_[profileHighAcquireBin] +=
            profileHighRawVToMWait;
        if (profileHighRawVToMWait >
            profileEdgeHighRawVToMWaitMaxByM_[profileHighAcquireBin])
            profileEdgeHighRawVToMWaitMaxByM_[profileHighAcquireBin] =
                profileHighRawVToMWait;
#endif
        SetFlag<HardEvent::M_FIX>(EVENT_ID4);
#if defined(GMM_STAGE_PROFILE_FIXPIPE_ACQUIRE_SPLIT)
        uint64_t profileHighL0cMToFixStart =
            ReadGmmProfileCounter();
#endif
        WaitFlag<HardEvent::M_FIX>(EVENT_ID4);
#if defined(GMM_STAGE_PROFILE_FIXPIPE_ACQUIRE_SPLIT)
        uint64_t profileHighL0cMToFixWait =
            ReadGmmProfileCounter() - profileHighL0cMToFixStart;
        profileEdgeHighL0cMToFixWaitByM_[profileHighAcquireBin] +=
            profileHighL0cMToFixWait;
        if (profileHighL0cMToFixWait >
            profileEdgeHighL0cMToFixWaitMaxByM_[profileHighAcquireBin])
            profileEdgeHighL0cMToFixWaitMaxByM_[profileHighAcquireBin] =
                profileHighL0cMToFixWait;
#endif
        uint64_t highDeqBits =
            DeqScalarBits(HIGH_DEQ_SCALE);
        deqParams.quantParams = {
            QuantMode_t::DEQF16, highDeqBits};
        SetFixpipePreQuantFlag(highDeqBits);
        PipeBarrier<PIPE_FIX>();
        Fixpipe<half, int32_t>(
            highHalf, l0cHigh, deqParams);
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
        profileEdgeFixpipeCommands_++;
#endif
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL) || \
    defined(GMM_STAGE_TRACE_ONE_TILE)
        FixpipeToVector(0U);
#else
        FixpipeToVector();
#endif
#else
        // StartHighFixpipeEarly() already acquired the raw arena and queued
        // the high transfer.  Wait for that transfer only after M has had a
        // chance to execute the final low/correction commands.
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL) || \
    defined(GMM_STAGE_TRACE_ONE_TILE)
        FixpipeToVector(0U);
#else
        FixpipeToVector();
#endif
#endif

        // The destinations are disjoint, so the raw-arena token can return
        // immediately before launching the low-component Fixpipe.
        SetFlag<HardEvent::V_M>(EVENT_ID1);
        WaitFlag<HardEvent::V_M>(EVENT_ID1);
        SetFlag<HardEvent::M_FIX>(EVENT_ID4);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID4);
        uint64_t lowDeqBits =
            DeqScalarBits(LOW_DEQ_SCALE);
        deqParams.quantParams = {
            QuantMode_t::DEQF16, lowDeqBits};
        SetFixpipePreQuantFlag(lowDeqBits);
        PipeBarrier<PIPE_FIX>();
        Fixpipe<half, int32_t>(
            lowHalf, l0cLow, deqParams);
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
        profileEdgeFixpipeCommands_++;
#endif
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL) || \
    defined(GMM_STAGE_TRACE_ONE_TILE)
        FixpipeToVector(1U);
#else
        FixpipeToVector();
#endif

        // Radix-7 stores -r*W in the corrected low component, so reconstruct
        // the original dot product with subtraction.
        Sub<half>(
            highHalf, highHalf, lowHalf,
            validElems);
        PipeBarrier<PIPE_V>();

        // The control casts here after low Fixpipe. The experimental path
        // consumes the equivalent FP16 image materialized in the dead
        // packed-scale producer slot before Cube/dequant.
#if defined(GMM_SCALE_COMPACT_EARLY_FP16)
        LocalTensor<half> channelScaleHalf = activeScaleFp16LT_;
#else
        LocalTensor<half> channelScaleHalf = lowHalf;
        Cast(channelScaleHalf, activeScaleFp32LT_,
             RoundMode::CAST_NONE, curColCount);
        PipeBarrier<PIPE_V>();
#endif

        LocalTensor<half> channelAccumHalf =
            fp32OutputLT_.ReinterpretCast<half>();
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
        uint64_t profileHalfAccumulateStart =
            ReadGmmProfileCounter();
#endif
        for (uint32_t row = 0U; row < curTokenNum; row++)
        {
            uint32_t rowOffset = row * curColCount;
            if (isFirstChannel)
            {
                Mul<half>(
                    channelAccumHalf[rowOffset],
                    highHalf[rowOffset],
                    channelScaleHalf, curColCount);
            }
            else
            {
                MulAddDst(
                    channelAccumHalf[rowOffset],
                    highHalf[rowOffset],
                    channelScaleHalf, curColCount);
            }
        }
        PipeBarrier<PIPE_V>();
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
        profileEdgeChannelAccumulate_ +=
            ReadGmmProfileCounter() - profileHalfAccumulateStart;
#endif

        if (isFinalChannel)
        {
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
            uint64_t profileHalfPerTokenStart =
                ReadGmmProfileCounter();
#endif
            for (uint32_t row = 0U; row < curTokenNum; row++)
            {
                uint32_t rowOffset = row * curColCount;
                half tokenScale =
                    perTokenScaleGm.GetValue(
                        tokenGmOffset + row);
                Muls<half>(
                    channelAccumHalf[rowOffset],
                    channelAccumHalf[rowOffset],
                    tokenScale, curColCount);
            }
            PipeBarrier<PIPE_V>();
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
            profileEdgeFinalScale_ +=
                ReadGmmProfileCounter() - profileHalfPerTokenStart;
            uint64_t profileHalfCopyoutStart =
                ReadGmmProfileCounter();
#endif

            // The cross-tile probe copies the persistent accumulator
            // directly, freeing the aliased raw/Phase-X arena for the next
            // X DMA. Control retains the established zero-Adds relay.
#if !defined(GMM_CROSS_TILE_X_PREFETCH)
            Adds<half>(
                highHalf, channelAccumHalf,
                static_cast<half>(static_cast<int>(0)),
                validElems);
            PipeBarrier<PIPE_V>();
#endif
#if defined(GMM_STAGE_PROFILE_EDGE_DETAIL)
            profileEdgeChannelAccumulate_ +=
                ReadGmmProfileCounter() - profileHalfCopyoutStart;
#endif
        }

        ReleaseRawFromVector();
    }

    template <bool isZN>
    __aicore__ inline void
    GMMA8W4MSDCompute<isZN>::AccumulateCombinedInt32(
        uint32_t curTokenAligned, uint32_t curColCount,
        bool isFirstChannel)
    {
        uint16_t mTurns = static_cast<uint16_t>(
            curTokenAligned / ROWS_FOR_MMAD_MSD);
        uint16_t nGroups =
            static_cast<uint16_t>(curColCount / 16U);
        uint32_t tileElems = curTokenAligned * curColCount;

        Cast(tmpAccumFp32LT_, tmpAccumInt32LT_,
             RoundMode::CAST_NONE, tileElems);
        PipeBarrier<PIPE_V>();
        ScaleNzFp32(mTurns, nGroups, tmpAccumFp32LT_);
        PipeBarrier<PIPE_V>();

        if (isFirstChannel)
        {
            Adds<float>(fp32OutputLT_, tmpAccumFp32LT_,
                        0.0f, tileElems);
        }
        else
        {
            Add<float>(fp32OutputLT_, fp32OutputLT_,
                       tmpAccumFp32LT_, tileElems);
        }
        PipeBarrier<PIPE_V>();
    }

    // ============================================================
    // DequantAndAccumulateMSD
    //
    // combined = 16*C_high + C_low + 8*C_weight_sum.
    // ============================================================
    template <bool isZN>
    __aicore__ inline void GMMA8W4MSDCompute<isZN>::DequantAndAccumulateMSD(
        uint32_t curTokenAligned, uint32_t curColCount,
        bool isFirstChannel,
        LocalTensor<int32_t> l0cHigh, LocalTensor<int32_t> l0cLow,
        LocalTensor<int32_t> l0cWColSum)
    {
        uint16_t mTurns = static_cast<uint16_t>(
            curTokenAligned / ROWS_FOR_MMAD_MSD);
        uint16_t nGroups =
            static_cast<uint16_t>(curColCount / 16U);
        uint32_t tileElems = curTokenAligned * curColCount;

        CopyRawFromL0C(
            mTurns, nGroups, l0cHigh, false);
        Muls<int32_t>(
            tmpAccumInt32LT_, tmpInt32LT_,
            static_cast<int32_t>(16), tileElems);
        ReleaseRawFromVector();

        CopyRawFromL0C(
            mTurns, nGroups, l0cLow,
            true);
        Add<int32_t>(
            tmpAccumInt32LT_, tmpAccumInt32LT_,
            tmpInt32LT_, tileElems);
        ReleaseRawFromVector();

        (void)l0cWColSum;

        AccumulateCombinedInt32(
            curTokenAligned, curColCount,
            isFirstChannel);
    }

} // namespace GROUPED_MATMUL
 
 #endif // ASCENDC_GROUPED_MATMUL_A8W4_MSD_H
