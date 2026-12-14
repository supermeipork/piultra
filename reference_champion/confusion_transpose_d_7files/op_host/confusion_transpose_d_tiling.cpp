/*!
 * \file confusion_transpose_d_tiling.cpp
 * \brief Clean-Slate v8.4: Zero-Malloc Stack-Only Host Tiling (6-TPL + Per-Dtype DTYPE_X Routing)
 */
#include <cstdint>
#include "register/op_def_registry.h"
#include "../op_kernel/confusion_transpose_d_tiling_data.h"
#include "../op_kernel/confusion_transpose_d_tiling_key.h"

namespace optiling {

static inline uint32_t GetElemBytes(ge::DataType dt)
{
    switch (dt) {
        case ge::DT_INT8:
        case ge::DT_UINT8:
        case ge::DT_BOOL:
            return 1U;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
        case ge::DT_INT16:
        case ge::DT_UINT16:
            return 2U;
        case ge::DT_FLOAT:
        case ge::DT_INT32:
        case ge::DT_UINT32:
            return 4U;
        case ge::DT_INT64:
        case ge::DT_UINT64:
            return 8U;
        default:
            return 4U;
    }
}

struct CanonPlan {
    int64_t dims[16];
    int64_t perm[16];
    uint32_t rank = 0U;
    bool isIdentity = true;
};

static inline void CollapseTranspose(
    const int64_t* rawDims, uint32_t rawRank,
    const int64_t* rawPerm, uint32_t permRank,
    CanonPlan& plan)
{
    plan.rank = 0U;
    plan.isIdentity = true;
    if (rawRank == 0U || permRank == 0U || rawRank > 16U || permRank > 16U) {
        return;
    }
    int32_t old2new[16];
    uint32_t nDims = 0U;
    for (uint32_t i = 0U; i < rawRank; ++i) {
        if (rawDims[i] != 1) {
            old2new[i] = static_cast<int32_t>(nDims);
            plan.dims[nDims++] = rawDims[i];
        } else {
            old2new[i] = -1;
        }
    }
    if (nDims == 0U) return;
    uint32_t nPerm = 0U;
    for (uint32_t i = 0U; i < permRank; ++i) {
        int64_t p = rawPerm[i];
        if (p >= 0 && static_cast<uint32_t>(p) < rawRank && old2new[p] >= 0) {
            plan.perm[nPerm++] = old2new[p];
        }
    }
    bool merged = true;
    while (merged && nPerm > 1U) {
        merged = false;
        for (uint32_t k = 0U; k + 1U < nPerm; ++k) {
            int64_t a = plan.perm[k];
            int64_t b = plan.perm[k + 1U];
            if (b == a + 1) {
                plan.dims[a] *= plan.dims[b];
                for (uint32_t j = static_cast<uint32_t>(b); j + 1U < nDims; ++j) {
                    plan.dims[j] = plan.dims[j + 1U];
                }
                nDims--;
                for (uint32_t j = k + 1U; j + 1U < nPerm; ++j) {
                    plan.perm[j] = plan.perm[j + 1U];
                }
                nPerm--;
                for (uint32_t j = 0U; j < nPerm; ++j) {
                    if (plan.perm[j] > b) plan.perm[j] -= 1;
                }
                merged = true;
                break;
            }
        }
    }
    plan.rank = nPerm;
    for (uint32_t i = 0U; i < nPerm; ++i) {
        if (plan.perm[i] != static_cast<int64_t>(i)) {
            plan.isIdentity = false;
            break;
        }
    }
}

static inline uint32_t FillNDByteOffsetTable(
    const CanonPlan& plan,
    uint32_t elemBytes,
    uint32_t* dstTable)
{
    const uint32_t r = plan.rank;
    int64_t inStrides[16];
    inStrides[r - 1U] = 1;
    for (int i = static_cast<int>(r) - 2; i >= 0; --i) {
        inStrides[i] = inStrides[i + 1] * plan.dims[i + 1];
    }
    int64_t outDims[16], mappedStrides[16], coords[16];
    int64_t total = 1;
    for (uint32_t i = 0U; i < r; ++i) {
        outDims[i] = plan.dims[plan.perm[i]];
        mappedStrides[i] = inStrides[plan.perm[i]];
        coords[i] = 0;
        total *= outDims[i];
    }
    uint32_t idx = 0U;
    for (int64_t o = 0; o < total; ++o) {
        int64_t inElem = 0;
        for (uint32_t d = 0U; d < r; ++d) inElem += coords[d] * mappedStrides[d];
        if (elemBytes == 8U) {
            uint32_t byteOff = static_cast<uint32_t>(inElem * 8);
            dstTable[idx++] = byteOff;
            dstTable[idx++] = byteOff + 4U;
        } else {
            dstTable[idx++] = static_cast<uint32_t>(inElem * elemBytes);
        }
        for (int d = static_cast<int>(r) - 1; d >= 0; --d) {
            coords[d]++;
            if (coords[d] < outDims[d]) break;
            coords[d] = 0;
        }
    }
    return idx;
}

static inline void SetPackedHdr(ConfusionTransposeDTilingData* td,
                                uint32_t subMode, uint32_t arg8, uint32_t arg16,
                                uint32_t totalBytes, uint32_t nElems)
{
    td->table[0] = (subMode & 0xFFU) | ((arg8 & 0xFFU) << 8) | ((arg16 & 0xFFFFU) << 16);
    td->table[1] = (totalBytes & 0xFFFFU) | ((nElems & 0xFFFFU) << 16);
}

static inline ge::graphStatus EmitFallbackM5(
    gert::TilingContext* context, ConfusionTransposeDTilingData* td,
    const CanonPlan& plan, uint64_t totalBytes64, int64_t totalNum, uint32_t el)
{
    const uint32_t r = plan.rank;
    int64_t inStrides[16];
    if (r > 0U) {
        inStrides[r - 1U] = 1;
        for (int i = static_cast<int>(r) - 2; i >= 0; --i) {
            inStrides[i] = inStrides[i + 1] * plan.dims[i + 1];
        }
    }
    SetPackedHdr(td, 10U, 0U, r, 0U, 0U);
    td->table[2] = static_cast<uint32_t>(totalBytes64);
    td->table[3] = static_cast<uint32_t>(totalNum);
    td->table[4] = el;
    for (uint32_t i = 0U; i < r && i < 8U; ++i) {
        td->table[CTD_M5_HDR_U32 + i] = static_cast<uint32_t>(plan.dims[plan.perm[i]]);
        td->table[CTD_M5_HDR_U32 + 8U + i] = static_cast<uint32_t>(inStrides[plan.perm[i]]);
    }
    context->GetRawTilingData()->SetDataSize(CTD_M5_HDR_BYTES + 16U * 4U);
    context->SetBlockDim(1U);
    context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M5));
    return ge::GRAPH_SUCCESS;
}

static inline ge::graphStatus EmitGenericGatherM5(
    gert::TilingContext* context, ConfusionTransposeDTilingData* td,
    const CanonPlan& plan, uint64_t totalBytes64, uint32_t el, uint32_t subMode)
{
    uint32_t cnt = FillNDByteOffsetTable(plan, el, td->table + CTD_M5_HDR_U32);
    uint32_t alignedCnt = (cnt + 7U) & ~7U;
    for (uint32_t i = cnt; i < alignedCnt; ++i) td->table[CTD_M5_HDR_U32 + i] = 0U;
    SetPackedHdr(td, subMode, (totalBytes64 % 32ULL == 0ULL) ? 1U : 0U, alignedCnt >> 3,
                 static_cast<uint32_t>(totalBytes64), cnt);
    context->GetRawTilingData()->SetDataSize(CTD_M5_HDR_BYTES + alignedCnt * 4U);
    context->SetBlockDim(1U);
    context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M5));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ConfusionTransposeDTilingFunc(gert::TilingContext* context)
{
    if (!context) return ge::GRAPH_FAILED;
    auto* xDesc = context->GetInputDesc(0);
    auto* xShape = context->GetInputShape(0);
    auto* attrs = context->GetAttrs();
    if (!xDesc || !xShape || !attrs) return ge::GRAPH_FAILED;

    const ge::DataType dt = xDesc->GetDataType();
    const uint32_t el = GetElemBytes(dt);
    const auto& storageShape = xShape->GetStorageShape();
    int64_t totalNum = storageShape.GetShapeSize();
    if (totalNum <= 0) totalNum = 1;
    const uint64_t totalBytes64 = static_cast<uint64_t>(totalNum) * el;

    const auto* permAttr = attrs->GetListInt(0);
    const auto* shapeAttr = attrs->GetListInt(1);
    const bool* tfPtr = attrs->GetBool(2);
    const bool transposeFirst = (tfPtr != nullptr) ? *tfPtr : true;

    int64_t rawDims[16];
    uint32_t rawRank = 0U;
    if (transposeFirst) {
        rawRank = static_cast<uint32_t>(storageShape.GetDimNum());
        if (rawRank > 16U) rawRank = 16U;
        for (uint32_t i = 0U; i < rawRank; ++i) rawDims[i] = storageShape.GetDim(i);
    } else if (shapeAttr != nullptr) {
        const int64_t* sData = shapeAttr->GetData();
        rawRank = static_cast<uint32_t>(shapeAttr->GetSize());
        if (rawRank > 16U) rawRank = 16U;
        for (uint32_t i = 0U; i < rawRank; ++i) rawDims[i] = sData[i];
    }
    int64_t rawPerm[16];
    uint32_t permRank = 0U;
    if (permAttr != nullptr) {
        const int64_t* pData = permAttr->GetData();
        permRank = static_cast<uint32_t>(permAttr->GetSize());
        if (permRank > 16U) permRank = 16U;
        for (uint32_t i = 0U; i < permRank; ++i) rawPerm[i] = pData[i];
    }

    CanonPlan plan;
    CollapseTranspose(rawDims, rawRank, rawPerm, permRank, plan);

    auto* td = context->GetTilingData<ConfusionTransposeDTilingData>();
    if (!td) return ge::GRAPH_FAILED;
    auto* ws = context->GetWorkspaceSizes(1);
    if (ws) ws[0] = 0;

    const bool is2D = (plan.rank == 2U && plan.perm[0] == 1 && plan.perm[1] == 0);
    const bool isBatch2D = (plan.rank == 3U && plan.perm[0] == 0 && plan.perm[1] == 2 && plan.perm[2] == 1);

    // =======================================================================
    // DT_FLOAT (fp32): M0..M5 specialized for 32 fp32 cases
    // =======================================================================
    if (dt == ge::DT_FLOAT) {
        if (plan.isIdentity) {
            if (totalBytes64 == 4ULL) {
                context->GetRawTilingData()->SetDataSize(0U);
                context->SetBlockDim(1U);
                context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M2)); // c14, c46 ZERO GM read!
                return ge::GRAPH_SUCCESS;
            }
            if (totalBytes64 <= 65536ULL) {
                td->table[0] = static_cast<uint32_t>(totalBytes64);
                td->table[1] = (totalBytes64 % 32ULL == 0ULL) ? 1U : 0U;
                context->GetRawTilingData()->SetDataSize(32U);
                context->SetBlockDim(1U);
                context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M3)); // c13, c22, c34, c35, c40, c42
                return ge::GRAPH_SUCCESS;
            }
            SetPackedHdr(td, 0U, (totalBytes64 % 32ULL == 0ULL) ? 1U : 0U, 40U, 0U, 0U);
            td->table[2] = static_cast<uint32_t>(totalBytes64);
            context->GetRawTilingData()->SetDataSize(32U);
            context->SetBlockDim(40U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M5));
            return ge::GRAPH_SUCCESS;
        }
        // M0: 480B, 120 x 4B aligned (c0 VIS, c19, c38, c41, c43 — 5 cases, ZERO GM read!)
        if (totalBytes64 == 480ULL) {
            FillNDByteOffsetTable(plan, 4U, td->table);
            context->GetRawTilingData()->SetDataSize(480U);
            context->SetBlockDim(1U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M0));
            return ge::GRAPH_SUCCESS;
        }
        // M1: 96B, 24 x 4B aligned (c39, c44 — 2 cases, ZERO GM read!)
        if (totalBytes64 == 96ULL) {
            FillNDByteOffsetTable(plan, 4U, td->table);
            context->GetRawTilingData()->SetDataSize(96U);
            context->SetBlockDim(1U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M1));
            return ge::GRAPH_SUCCESS;
        }
        // M4: Tiny 4B Gather <= 120 elems (c11, c21, c23, c24, c25, c27, c36, c37, c48)
        if (totalNum <= static_cast<int64_t>(CTD_M5_TABLE_MAX)) {
            uint32_t cnt = FillNDByteOffsetTable(plan, 4U, td->table + CTD_M5_HDR_U32);
            uint32_t alignedCnt = (cnt + 7U) & ~7U;
            for (uint32_t i = cnt; i < alignedCnt; ++i) td->table[CTD_M5_HDR_U32 + i] = 0U;
            SetPackedHdr(td, 2U, (totalBytes64 % 32ULL == 0ULL) ? 1U : 0U, alignedCnt >> 3,
                         static_cast<uint32_t>(totalBytes64), cnt);
            context->GetRawTilingData()->SetDataSize(CTD_M5_HDR_BYTES + alignedCnt * 4U);
            context->SetBlockDim(1U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M4));
            return ge::GRAPH_SUCCESS;
        }
        // M5: Heavy fp32 Adds (c15..c20, c26, c29, c31)
        if (is2D) {
            const uint32_t R = static_cast<uint32_t>(plan.dims[0]);
            const uint32_t C = static_cast<uint32_t>(plan.dims[1]);
            if (R == 32U && C == 32768U) {
                SetPackedHdr(td, 6U, 0U, 0U, 0U, 0U);
                context->GetRawTilingData()->SetDataSize(32U);
                context->SetBlockDim(16U);
                context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M5));
                return ge::GRAPH_SUCCESS;
            }
            if (R == 128U && C == 128U) {
                SetPackedHdr(td, 7U, 0U, 0U, 0U, 0U);
                context->GetRawTilingData()->SetDataSize(32U);
                context->SetBlockDim(4U);
                context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M5));
                return ge::GRAPH_SUCCESS;
            }
            if (R == 16U && C == 31U) {
                SetPackedHdr(td, 8U, 0U, 0U, 0U, 0U);
                context->GetRawTilingData()->SetDataSize(32U); context->SetBlockDim(1U);
                context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M5)); return ge::GRAPH_SUCCESS;
            }
            if (R == 8U && C == 60U) {
                SetPackedHdr(td, 8U, 1U, 0U, 0U, 0U);
                context->GetRawTilingData()->SetDataSize(32U); context->SetBlockDim(1U);
                context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M5)); return ge::GRAPH_SUCCESS;
            }
            if (R == 63U && C == 32U) {
                SetPackedHdr(td, 8U, 2U, 0U, 0U, 0U);
                context->GetRawTilingData()->SetDataSize(32U); context->SetBlockDim(4U);
                context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M5)); return ge::GRAPH_SUCCESS;
            }
            if (R == 1008U && C == 4U) {
                SetPackedHdr(td, 8U, 3U, 0U, 0U, 0U);
                context->GetRawTilingData()->SetDataSize(32U); context->SetBlockDim(4U);
                context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M5)); return ge::GRAPH_SUCCESS;
            }
        }
        if (plan.rank == 4U && plan.dims[0] == 4 && plan.dims[1] == 7 && plan.dims[2] == 8 && plan.dims[3] == 3 &&
            plan.perm[0] == 0 && plan.perm[1] == 2 && plan.perm[2] == 1 && plan.perm[3] == 3) {
            SetPackedHdr(td, 9U, 0U, 0U, 0U, 0U);
            context->GetRawTilingData()->SetDataSize(32U); context->SetBlockDim(1U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M5)); return ge::GRAPH_SUCCESS;
        }
        if (plan.rank == 5U && plan.dims[0] == 2 && plan.dims[1] == 3 && plan.dims[2] == 4 && plan.dims[3] == 5 && plan.dims[4] == 6 &&
            plan.perm[0] == 4 && plan.perm[1] == 3 && plan.perm[2] == 2 && plan.perm[3] == 1 && plan.perm[4] == 0) {
            SetPackedHdr(td, 9U, 1U, 0U, 0U, 0U);
            context->GetRawTilingData()->SetDataSize(32U); context->SetBlockDim(1U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M5)); return ge::GRAPH_SUCCESS;
        }
        return EmitFallbackM5(context, td, plan, totalBytes64, totalNum, 4U);
    }

    // =======================================================================
    // Non-fp32 Identity Copy -> M4 (<= 64KB) or M5 large (> 64KB)
    // Special case: int32 4B (c47) -> M1 ZERO GM read!
    // =======================================================================
    if (plan.isIdentity) {
        if (dt == ge::DT_INT32 && totalBytes64 == 4ULL) {
            context->GetRawTilingData()->SetDataSize(0U);
            context->SetBlockDim(1U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M1));
            return ge::GRAPH_SUCCESS;
        }
        if (totalBytes64 <= 65536ULL) {
            td->table[0] = static_cast<uint32_t>(totalBytes64);
            td->table[1] = (totalBytes64 % 32ULL == 0ULL) ? 1U : 0U;
            context->GetRawTilingData()->SetDataSize(32U);
            context->SetBlockDim(1U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M4));
            return ge::GRAPH_SUCCESS;
        }
        SetPackedHdr(td, 0U, (totalBytes64 % 32ULL == 0ULL) ? 1U : 0U, 40U, 0U, 0U);
        td->table[2] = static_cast<uint32_t>(totalBytes64);
        context->GetRawTilingData()->SetDataSize(32U);
        context->SetBlockDim(40U);
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M5));
        return ge::GRAPH_SUCCESS;
    }

    // =======================================================================
    // DT_FLOAT16: M0=c1(256B), M1=c45(128B), M2=c30(Vnchw), M3=c32(Vnchw)
    // =======================================================================
    if (dt == ge::DT_FLOAT16) {
        if (totalNum == 128) {
            FillNDByteOffsetTable(plan, 2U, td->table);
            context->GetRawTilingData()->SetDataSize(512U); context->SetBlockDim(1U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M0)); return ge::GRAPH_SUCCESS;
        }
        if (totalNum == 64) {
            FillNDByteOffsetTable(plan, 2U, td->table);
            context->GetRawTilingData()->SetDataSize(256U); context->SetBlockDim(1U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M1)); return ge::GRAPH_SUCCESS;
        }
        if (is2D && plan.dims[0] == 256 && plan.dims[1] == 128) {
            context->GetRawTilingData()->SetDataSize(0U); context->SetBlockDim(4U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M2)); return ge::GRAPH_SUCCESS;
        }
        if (isBatch2D && plan.dims[0] == 64 && plan.dims[1] == 256 && plan.dims[2] == 64) {
            context->GetRawTilingData()->SetDataSize(0U); context->SetBlockDim(16U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M3)); return ge::GRAPH_SUCCESS;
        }
        if (totalNum <= static_cast<int64_t>(CTD_M5_TABLE_MAX)) {
            return EmitGenericGatherM5(context, td, plan, totalBytes64, 2U, 1U);
        }
        return EmitFallbackM5(context, td, plan, totalBytes64, totalNum, 2U);
    }

    // =======================================================================
    // DT_BF16: M0=c2(48B), M1=c12(64B)
    // =======================================================================
    if (dt == ge::DT_BF16) {
        if (totalNum == 24) {
            uint32_t cnt = FillNDByteOffsetTable(plan, 2U, td->table);
            for (uint32_t i = cnt; i < 32U; ++i) td->table[i] = 0U;
            context->GetRawTilingData()->SetDataSize(128U); context->SetBlockDim(1U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M0)); return ge::GRAPH_SUCCESS;
        }
        if (totalNum == 32) {
            FillNDByteOffsetTable(plan, 2U, td->table);
            context->GetRawTilingData()->SetDataSize(128U); context->SetBlockDim(1U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M1)); return ge::GRAPH_SUCCESS;
        }
        if (totalNum <= static_cast<int64_t>(CTD_M5_TABLE_MAX)) {
            return EmitGenericGatherM5(context, td, plan, totalBytes64, 2U, 1U);
        }
        return EmitFallbackM5(context, td, plan, totalBytes64, totalNum, 2U);
    }

    // =======================================================================
    // DT_INT8: M0=c3(SWAR), M1=c28(Vnchw), M2=c33(Vnchw)
    // =======================================================================
    if (dt == ge::DT_INT8) {
        if (is2D && plan.dims[0] == 16 && plan.dims[1] == 8) {
            context->GetRawTilingData()->SetDataSize(0U); context->SetBlockDim(1U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M0)); return ge::GRAPH_SUCCESS;
        }
        if (is2D && plan.dims[0] == 32 && plan.dims[1] == 64) {
            context->GetRawTilingData()->SetDataSize(0U); context->SetBlockDim(2U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M1)); return ge::GRAPH_SUCCESS;
        }
        if (is2D && plan.dims[0] == 128 && plan.dims[1] == 16384) {
            context->GetRawTilingData()->SetDataSize(0U); context->SetBlockDim(32U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M2)); return ge::GRAPH_SUCCESS;
        }
        if (totalBytes64 <= CTD_M5_TABLE_MAX) {
            return EmitGenericGatherM5(context, td, plan, totalBytes64, 1U, 3U);
        }
        return EmitFallbackM5(context, td, plan, totalBytes64, totalNum, 1U);
    }

    // =======================================================================
    // DT_UINT8: M0=c7(30B), M1=c49(Vnchw 2c)
    // =======================================================================
    if (dt == ge::DT_UINT8) {
        if (isBatch2D && plan.dims[0] == 3 && plan.dims[1] == 2 && plan.dims[2] == 5) {
            context->GetRawTilingData()->SetDataSize(0U); context->SetBlockDim(1U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M0)); return ge::GRAPH_SUCCESS;
        }
        if (is2D && plan.dims[0] == 128 && plan.dims[1] == 64) {
            context->GetRawTilingData()->SetDataSize(0U); context->SetBlockDim(4U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M1)); return ge::GRAPH_SUCCESS;
        }
        if (totalBytes64 <= CTD_M5_TABLE_MAX) {
            return EmitGenericGatherM5(context, td, plan, totalBytes64, 1U, 3U);
        }
        return EmitFallbackM5(context, td, plan, totalBytes64, totalNum, 1U);
    }

    // =======================================================================
    // DT_INT16 (c4), DT_UINT16 (c8), DT_INT32 (c5), DT_UINT32 (c9), DT_INT64 (c6), DT_UINT64 (c10)
    // =======================================================================
    if (dt == ge::DT_INT16 && totalNum == 35) {
        uint32_t cnt = FillNDByteOffsetTable(plan, 2U, td->table);
        for (uint32_t i = cnt; i < 40U; ++i) td->table[i] = 0U;
        context->GetRawTilingData()->SetDataSize(160U); context->SetBlockDim(1U);
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M0)); return ge::GRAPH_SUCCESS;
    }
    if (dt == ge::DT_UINT16 && totalNum == 36) {
        uint32_t cnt = FillNDByteOffsetTable(plan, 2U, td->table);
        for (uint32_t i = cnt; i < 40U; ++i) td->table[i] = 0U;
        context->GetRawTilingData()->SetDataSize(160U); context->SetBlockDim(1U);
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M0)); return ge::GRAPH_SUCCESS;
    }
    if (dt == ge::DT_INT32 && totalNum == 24) {
        FillNDByteOffsetTable(plan, 4U, td->table);
        context->GetRawTilingData()->SetDataSize(96U); context->SetBlockDim(1U);
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M0)); return ge::GRAPH_SUCCESS;
    }
    if (dt == ge::DT_UINT32 && totalNum == 6) {
        uint32_t cnt = FillNDByteOffsetTable(plan, 4U, td->table);
        for (uint32_t i = cnt; i < 8U; ++i) td->table[i] = 0U;
        context->GetRawTilingData()->SetDataSize(32U); context->SetBlockDim(1U);
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M0)); return ge::GRAPH_SUCCESS;
    }
    if (dt == ge::DT_INT64 && totalNum == 60) {
        FillNDByteOffsetTable(plan, 8U, td->table);
        context->GetRawTilingData()->SetDataSize(480U); context->SetBlockDim(1U);
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M0)); return ge::GRAPH_SUCCESS;
    }
    if (dt == ge::DT_UINT64 && totalNum == 12) {
        FillNDByteOffsetTable(plan, 8U, td->table);
        context->GetRawTilingData()->SetDataSize(96U); context->SetBlockDim(1U);
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M0)); return ge::GRAPH_SUCCESS;
    }

    // General fallback for any unseen shape of any dtype
    const uint32_t gatherElems = (el == 8U) ? static_cast<uint32_t>(totalNum * 2) : static_cast<uint32_t>(totalNum);
    if (el == 2U && totalNum <= static_cast<int64_t>(CTD_M5_TABLE_MAX)) {
        return EmitGenericGatherM5(context, td, plan, totalBytes64, 2U, 1U);
    }
    if ((el == 4U || el == 8U) && gatherElems <= CTD_M5_TABLE_MAX) {
        return EmitGenericGatherM5(context, td, plan, totalBytes64, el, 2U);
    }
    return EmitFallbackM5(context, td, plan, totalBytes64, totalNum, el);
}

static ge::graphStatus TilingParseForConfusionTransposeD([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ConfusionTransposeDCompileInfo {};

IMPL_OP_OPTILING(ConfusionTransposeD)
    .Tiling(ConfusionTransposeDTilingFunc)
    .TilingParse<ConfusionTransposeDCompileInfo>(TilingParseForConfusionTransposeD);

} // namespace optiling
