#ifndef QWEN35_PROJECTION_TILES_TILING_H
#define QWEN35_PROJECTION_TILES_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Qwen35ProjectionWideW4Group32ResidualCarrierTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, residualK);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionWideW4Group128ResidualCarrierTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, residualK);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(
    Qwen35ProjectionWideW4Group128ResidualCarrierL1ResidentTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, residualK);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionWideW4A16Group128CarrierTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(
    Qwen35ProjectionWideW4A16Group128CompactScaleCarrierTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionWideW8Group128CarrierTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionWideW8Group128CarrierRow0TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(
    Qwen35ProjectionWideW8Group128CarrierN8192L1ResidentTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(
    Qwen35ProjectionWideW8Group128CarrierN8192PanelPackedL1ResidentTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(
    Qwen35ProjectionWideW8Group128CarrierK2560L1ResidentTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(
    Qwen35ProjectionWideW8Group128CarrierK2560L1MCompletionEventTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(
    Qwen35ProjectionWideW8Group128CarrierN2560L1ResidentTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(
    Qwen35ProjectionWideW8Group128CarrierN2560PanelPackedL1ResidentTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionWideM64W8Group128CarrierTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedW8Group128CarrierTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedW8Group128TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedM64TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedK4096TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedK9216TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedM64K9216TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedN32TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedN32PairTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedN32PairPreparedTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedM64N32TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedN1024TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedM64N1024TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedK4096N2560TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(
    Qwen35ProjectionTilePackedK4096N2560L1ResidentTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedM64K4096N2560TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedK9216N2560TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedM64K9216N2560TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedM128K20480N2560TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(
    Qwen35DFlashProjectionTilePackedM128K20480N2560NativeCubeTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(
    Qwen35DFlashProjectionTilePackedM16K20480N2560NativeCubeTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedN4096TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionSourceFp16N1024TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionSourceFp16N4096TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedN4096L1ResidentTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedN4096L1ResidentRow0TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedM64N4096TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedN8192TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedN8192L1ResidentTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(
    Qwen35ProjectionTilePackedN8192PanelPackedL1ResidentTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedN8192PairL1ResidentTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedN8192L1ResidentRow0TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedM64N8192TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedN9216TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedM64N9216TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTilePackedM64K4096TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(Qwen35ProjectionTileOutInTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, layout);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionWideW4Group32ResidualCarrier,
    Qwen35ProjectionWideW4Group32ResidualCarrierTilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionWideW4Group128ResidualCarrier,
    Qwen35ProjectionWideW4Group128ResidualCarrierTilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionWideW4Group128ResidualCarrierL1Resident,
    Qwen35ProjectionWideW4Group128ResidualCarrierL1ResidentTilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionWideW4A16Group128Carrier,
    Qwen35ProjectionWideW4A16Group128CarrierTilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionWideW4A16Group128CompactScaleCarrier,
    Qwen35ProjectionWideW4A16Group128CompactScaleCarrierTilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionWideW8Group128Carrier,
    Qwen35ProjectionWideW8Group128CarrierTilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionWideW8Group128CarrierRow0,
    Qwen35ProjectionWideW8Group128CarrierRow0TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionWideW8Group128CarrierN8192L1Resident,
    Qwen35ProjectionWideW8Group128CarrierN8192L1ResidentTilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionWideW8Group128CarrierN8192PanelPackedL1Resident,
    Qwen35ProjectionWideW8Group128CarrierN8192PanelPackedL1ResidentTilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionWideW8Group128CarrierK2560L1Resident,
    Qwen35ProjectionWideW8Group128CarrierK2560L1ResidentTilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionWideW8Group128CarrierK2560L1MCompletionEvent,
    Qwen35ProjectionWideW8Group128CarrierK2560L1MCompletionEventTilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionWideW8Group128CarrierN2560L1Resident,
    Qwen35ProjectionWideW8Group128CarrierN2560L1ResidentTilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionWideW8Group128CarrierN2560PanelPackedL1Resident,
    Qwen35ProjectionWideW8Group128CarrierN2560PanelPackedL1ResidentTilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionWideM64W8Group128Carrier,
    Qwen35ProjectionWideM64W8Group128CarrierTilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedW8Group128Carrier,
    Qwen35ProjectionTilePackedW8Group128CarrierTilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedW8Group128,
    Qwen35ProjectionTilePackedW8Group128TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePacked, Qwen35ProjectionTilePackedTilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedM64, Qwen35ProjectionTilePackedM64TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedK4096,
    Qwen35ProjectionTilePackedK4096TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedK9216,
    Qwen35ProjectionTilePackedK9216TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedM64K9216,
    Qwen35ProjectionTilePackedM64K9216TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedN32,
    Qwen35ProjectionTilePackedN32TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedN32Pair,
    Qwen35ProjectionTilePackedN32PairTilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedN32PairPrepared,
    Qwen35ProjectionTilePackedN32PairPreparedTilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedM64N32,
    Qwen35ProjectionTilePackedM64N32TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedN1024,
    Qwen35ProjectionTilePackedN1024TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedM64N1024,
    Qwen35ProjectionTilePackedM64N1024TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedK4096N2560,
    Qwen35ProjectionTilePackedK4096N2560TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedK4096N2560L1Resident,
    Qwen35ProjectionTilePackedK4096N2560L1ResidentTilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedM64K4096N2560,
    Qwen35ProjectionTilePackedM64K4096N2560TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedK9216N2560,
    Qwen35ProjectionTilePackedK9216N2560TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedM64K9216N2560,
    Qwen35ProjectionTilePackedM64K9216N2560TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedM128K20480N2560,
    Qwen35ProjectionTilePackedM128K20480N2560TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35DFlashProjectionTilePackedM128K20480N2560NativeCube,
    Qwen35DFlashProjectionTilePackedM128K20480N2560NativeCubeTilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35DFlashProjectionTilePackedM16K20480N2560NativeCube,
    Qwen35DFlashProjectionTilePackedM16K20480N2560NativeCubeTilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedN4096,
    Qwen35ProjectionTilePackedN4096TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionSourceFp16N1024,
    Qwen35ProjectionSourceFp16N1024TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionSourceFp16N4096,
    Qwen35ProjectionSourceFp16N4096TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedN4096L1Resident,
    Qwen35ProjectionTilePackedN4096L1ResidentTilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedN4096L1ResidentRow0,
    Qwen35ProjectionTilePackedN4096L1ResidentRow0TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedM64N4096,
    Qwen35ProjectionTilePackedM64N4096TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedN8192,
    Qwen35ProjectionTilePackedN8192TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedN8192L1Resident,
    Qwen35ProjectionTilePackedN8192L1ResidentTilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedN8192PanelPackedL1Resident,
    Qwen35ProjectionTilePackedN8192PanelPackedL1ResidentTilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedN8192PairL1Resident,
    Qwen35ProjectionTilePackedN8192PairL1ResidentTilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedN8192L1ResidentRow0,
    Qwen35ProjectionTilePackedN8192L1ResidentRow0TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedM64N8192,
    Qwen35ProjectionTilePackedM64N8192TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedN9216,
    Qwen35ProjectionTilePackedN9216TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedM64N9216,
    Qwen35ProjectionTilePackedM64N9216TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTilePackedM64K4096,
    Qwen35ProjectionTilePackedM64K4096TilingData)
REGISTER_TILING_DATA_CLASS(
    Qwen35ProjectionTileOutIn, Qwen35ProjectionTileOutInTilingData)
}  // namespace optiling

#endif  // QWEN35_PROJECTION_TILES_TILING_H
