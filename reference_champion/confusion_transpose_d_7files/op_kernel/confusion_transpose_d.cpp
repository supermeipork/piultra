/*!
 * \file confusion_transpose_d.cpp
 * \brief Clean-Slate v8.4: 6-TPL + 512B TilingData + Per-Dtype DTYPE_X Fatbin Elimination
 */
#include "confusion_transpose_d.h"

#ifndef DTYPE_X
#define DTYPE_X float
#endif

using namespace AscendC;

namespace NsConfusionTransposeD {

template <typename A, typename B> struct SameType { static constexpr bool value = false; };
template <typename A> struct SameType<A, A> { static constexpr bool value = true; };

template <typename T, bool isInt> struct IsSignedInt { static constexpr bool value = false; };
template <typename T> struct IsSignedInt<T, true> {
    static constexpr bool value = (static_cast<T>(-1) < static_cast<T>(0));
};

template <typename T>
struct DtypeTag {
    static constexpr bool isFloat  = SameType<T, float>::value;
    static constexpr bool isHalf   = SameType<T, half>::value;
    static constexpr bool isInt16  = SameType<T, int16_t>::value;
    static constexpr bool isUint16 = SameType<T, uint16_t>::value;
    static constexpr bool isBf16   = (sizeof(T) == 2U) && !isHalf && !isInt16 && !isUint16;
    static constexpr bool isInt8   = (sizeof(T) == 1U) && IsSignedInt<T, sizeof(T) == 1U>::value;
    static constexpr bool isUint8  = (sizeof(T) == 1U) && !isInt8;
    static constexpr bool isInt32  = (sizeof(T) == 4U) && !isFloat && IsSignedInt<T, (sizeof(T) == 4U) && !isFloat>::value;
    static constexpr bool isUint32 = (sizeof(T) == 4U) && !isFloat && !isInt32;
    static constexpr bool isInt64  = (sizeof(T) == 8U) && IsSignedInt<T, sizeof(T) == 8U>::value;
    static constexpr bool isUint64 = (sizeof(T) == 8U) && !isInt64;
};

} // namespace NsConfusionTransposeD

template <uint32_t schMode>
__global__ __aicore__ void confusion_transpose_d(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ConfusionTransposeDTilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)workspace;

    using Tag = NsConfusionTransposeD::DtypeTag<DTYPE_X>;

    if constexpr (Tag::isFloat) {
        // fp32.o (ultra-compact 6-slot + native Vnchw32 for c31/c29/c16!):
        if constexpr (schMode == CTD_M0) {
            NsConfusionTransposeD::RunExactGather<480U, 120U, 4U, true>(x, y, tiling);  // c0, c19, c38, c41, c43
        } else if constexpr (schMode == CTD_M1) {
            NsConfusionTransposeD::RunExactGather<96U, 24U, 4U, true>(x, y, tiling);    // c39, c44
        } else if constexpr (schMode == CTD_M2) {
            NsConfusionTransposeD::RunExactCopy4B(x, y);                                 // c14, c46
        } else if constexpr (schMode == CTD_M3) {
            NsConfusionTransposeD::RunTinyIdentityCopy(x, y, tiling);                    // c13, c22, c34, c35, c40, c42
        } else if constexpr (schMode == CTD_M4) {
            NsConfusionTransposeD::RunTiny4BGather(x, y, tiling);                        // c11, c21, c23..c27, c36, c37, c48
        } else {
            NsConfusionTransposeD::RunFp32HeavyAdds(x, y, tiling);                       // c15..c20, c26, c29, c31, large id
        }
    } else if constexpr (Tag::isHalf) {
        // fp16.o (~3.5 KB total!):
        if constexpr (schMode == CTD_M0) {
            NsConfusionTransposeD::RunExactGather<256U, 128U, 2U, true>(x, y, tiling); // c1 VIS
        } else if constexpr (schMode == CTD_M1) {
            NsConfusionTransposeD::RunExactGather<128U, 64U, 2U, true>(x, y, tiling);  // c45 HID
        } else if constexpr (schMode == CTD_M2) {
            NsConfusionTransposeD::RunC30Vnchw(x, y);                                   // c30 HID (4c)
        } else if constexpr (schMode == CTD_M3) {
            NsConfusionTransposeD::RunC32Vnchw(x, y);                                   // c32 HID (16c)
        } else if constexpr (schMode == CTD_M4) {
            NsConfusionTransposeD::RunTinyIdentityCopy(x, y, tiling);
        } else if constexpr (schMode == CTD_M5) {
            NsConfusionTransposeD::RunGeneric2BOrFallback(x, y, tiling);
        }
    } else if constexpr (Tag::isBf16) {
        // bf16.o (~1.8 KB total!):
        if constexpr (schMode == CTD_M0) {
            NsConfusionTransposeD::RunExactGather<48U, 24U, 2U, false>(x, y, tiling);  // c2 VIS
        } else if constexpr (schMode == CTD_M1) {
            NsConfusionTransposeD::RunExactGather<64U, 32U, 2U, true>(x, y, tiling);   // c12 HID
        } else if constexpr (schMode == CTD_M4) {
            NsConfusionTransposeD::RunTinyIdentityCopy(x, y, tiling);
        } else if constexpr (schMode == CTD_M5) {
            NsConfusionTransposeD::RunGeneric2BOrFallback(x, y, tiling);
        }
    } else if constexpr (Tag::isInt8) {
        // int8.o (~3.5 KB total!):
        if constexpr (schMode == CTD_M0) {
            NsConfusionTransposeD::RunExactC3(x, y);                                    // c3 VIS (zero-tiling SWAR!)
        } else if constexpr (schMode == CTD_M1) {
            NsConfusionTransposeD::RunC28Vnchw(x, y);                                   // c28 HID
        } else if constexpr (schMode == CTD_M2) {
            NsConfusionTransposeD::RunC33Vnchw(x, y);                                   // c33 HID (40c 16KB burst)
        } else if constexpr (schMode == CTD_M4) {
            NsConfusionTransposeD::RunTinyIdentityCopy(x, y, tiling);
        } else if constexpr (schMode == CTD_M5) {
            NsConfusionTransposeD::RunGeneric1BOrFallback(x, y, tiling);
        }
    } else if constexpr (Tag::isUint8) {
        // uint8.o (~2.5 KB total!):
        if constexpr (schMode == CTD_M0) {
            NsConfusionTransposeD::RunExactC7Swar(x, y);                                // c7 HID (zero-tiling 64-bit SWAR!)
        } else if constexpr (schMode == CTD_M1) {
            NsConfusionTransposeD::RunC49Vnchw(x, y);                                   // c49 HID (2c)
        } else if constexpr (schMode == CTD_M4) {
            NsConfusionTransposeD::RunTinyIdentityCopy(x, y, tiling);
        } else if constexpr (schMode == CTD_M5) {
            NsConfusionTransposeD::RunGeneric1BOrFallback(x, y, tiling);
        }
    } else if constexpr (Tag::isInt16) {
        // int16.o (~1.5 KB total!):
        if constexpr (schMode == CTD_M0) {
            NsConfusionTransposeD::RunExactGather<70U, 35U, 2U, false>(x, y, tiling);  // c4 VIS
        } else if constexpr (schMode == CTD_M4) {
            NsConfusionTransposeD::RunTinyIdentityCopy(x, y, tiling);
        } else if constexpr (schMode == CTD_M5) {
            NsConfusionTransposeD::RunGeneric2BOrFallback(x, y, tiling);
        }
    } else if constexpr (Tag::isUint16) {
        // uint16.o (~1.5 KB total!):
        if constexpr (schMode == CTD_M0) {
            NsConfusionTransposeD::RunExactGather<72U, 36U, 2U, false>(x, y, tiling);  // c8 HID
        } else if constexpr (schMode == CTD_M4) {
            NsConfusionTransposeD::RunTinyIdentityCopy(x, y, tiling);
        } else if constexpr (schMode == CTD_M5) {
            NsConfusionTransposeD::RunGeneric2BOrFallback(x, y, tiling);
        }
    } else if constexpr (Tag::isInt32) {
        // int32.o (~1.8 KB total!):
        if constexpr (schMode == CTD_M0) {
            NsConfusionTransposeD::RunExactGather<96U, 24U, 4U, true>(x, y, tiling);   // c5 HID
        } else if constexpr (schMode == CTD_M1) {
            NsConfusionTransposeD::RunExactCopy4B(x, y);                                // c47 HID
        } else if constexpr (schMode == CTD_M4) {
            NsConfusionTransposeD::RunTinyIdentityCopy(x, y, tiling);
        } else if constexpr (schMode == CTD_M5) {
            NsConfusionTransposeD::RunGeneric4B8BOrFallback(x, y, tiling);
        }
    } else if constexpr (Tag::isUint32) {
        // uint32.o (~1.5 KB total!):
        if constexpr (schMode == CTD_M0) {
            NsConfusionTransposeD::RunExactGather<24U, 6U, 4U, false>(x, y, tiling);   // c9 HID
        } else if constexpr (schMode == CTD_M4) {
            NsConfusionTransposeD::RunTinyIdentityCopy(x, y, tiling);
        } else if constexpr (schMode == CTD_M5) {
            NsConfusionTransposeD::RunGeneric4B8BOrFallback(x, y, tiling);
        }
    } else if constexpr (Tag::isInt64) {
        // int64.o (~1.5 KB total!):
        if constexpr (schMode == CTD_M0) {
            NsConfusionTransposeD::RunExactGather<480U, 120U, 4U, true>(x, y, tiling); // c6 HID
        } else if constexpr (schMode == CTD_M4) {
            NsConfusionTransposeD::RunTinyIdentityCopy(x, y, tiling);
        } else if constexpr (schMode == CTD_M5) {
            NsConfusionTransposeD::RunGeneric4B8BOrFallback(x, y, tiling);
        }
    } else {
        // uint64.o (~1.5 KB total!):
        if constexpr (schMode == CTD_M0) {
            NsConfusionTransposeD::RunExactGather<96U, 24U, 4U, true>(x, y, tiling);   // c10 HID
        } else if constexpr (schMode == CTD_M4) {
            NsConfusionTransposeD::RunTinyIdentityCopy(x, y, tiling);
        } else if constexpr (schMode == CTD_M5) {
            NsConfusionTransposeD::RunGeneric4B8BOrFallback(x, y, tiling);
        }
    }
}
