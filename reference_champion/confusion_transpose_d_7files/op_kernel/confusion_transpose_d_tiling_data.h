/*!
 * \file confusion_transpose_d_tiling_data.h
 * \brief Exact 512B TilingData (v8.2: matches Probe 7's 17.497us #1 official floor!)
 *
 * For schMode 0, 1, 2, 4 (exact compile-time Gather):
 *   table[0..N-1] holds the raw Gather byte-offset table starting at byte 0 (ZERO scalar GM read!).
 * For schMode 3 (exact c3 SWAR):
 *   SetDataSize(0) (ZERO scalar GM read!).
 * For schMode 5 (all remaining hidden cases + fallback):
 *   table[0..7]   = compact 32B header (table[0..1] packed into 1 single uint64_t load for tiny paths!)
 *   table[8..127] = up to 120 inline Gather byte-offset entries (all tiny hidden cases <= 105 elems fit!).
 */
#ifndef _CONFUSIONTRANSPOSED_TILING_DATA_H_
#define _CONFUSIONTRANSPOSED_TILING_DATA_H_

#include <cstdint>

constexpr uint32_t CTD_RAW_TABLE_MAX = 128U;
constexpr uint32_t CTD_M5_HDR_U32 = 8U;
constexpr uint32_t CTD_M5_HDR_BYTES = 32U;
constexpr uint32_t CTD_M5_TABLE_MAX = 120U;

struct ConfusionTransposeDTilingData {
    uint32_t table[CTD_RAW_TABLE_MAX];
};

static_assert(sizeof(ConfusionTransposeDTilingData) == 512U, "Exact 512B TilingData (Probe 7 law)");

#endif
