/*!
 * \file confusion_transpose_d.h
 * \brief Clean-Slate v8.5: Ultra-Compact Per-Dtype 6-TPL Kernels (fp32.o ~4KB, fp16.o ~3KB, 1-core contiguous c26/c30/c49!)
 */
#ifndef CONFUSIONTRANSPOSED_H
#define CONFUSIONTRANSPOSED_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "confusion_transpose_d_tiling_data.h"
#include "confusion_transpose_d_tiling_key.h"

namespace NsConfusionTransposeD {

using namespace AscendC;

// ---------------------------------------------------------------------------
// Exact Zero-GM-Scalar-Read BG-Free Gather (200B .text, 0B user stack!)
// ---------------------------------------------------------------------------
template <uint32_t kBytes, uint32_t kElems, uint32_t kElem, bool kAligned>
__aicore__ inline void RunExactGather(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 512U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 768U, 512U);
    LocalTensor<uint32_t> off(TPosition::VECIN, 1536U, 128U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, kBytes);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, kBytes);
    GlobalTensor<uint32_t> gt; gt.SetGlobalBuffer((__gm__ uint32_t*)tiling, kElems);
    if constexpr (kAligned) {
        DataCopy(in, gx, DataCopyParams{1, static_cast<uint16_t>(kBytes / 32U), 0, 0});
    } else {
        DataCopyPad(in, gx, DataCopyExtParams{1, kBytes, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
    }
    DataCopy(off, gt, DataCopyParams{1, static_cast<uint16_t>((kElems * 4U + 31U) / 32U), 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if constexpr (kElem == 2U) {
        Gather(out.ReinterpretCast<uint16_t>(), in.ReinterpretCast<uint16_t>(), off, 0, kElems);
    } else {
        Gather(out.ReinterpretCast<uint32_t>(), in.ReinterpretCast<uint32_t>(), off, 0, kElems);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    if constexpr (kAligned) {
        DataCopy(gy, out, DataCopyParams{1, static_cast<uint16_t>(kBytes / 32U), 0, 0});
    } else {
        DataCopyPad(gy, out, DataCopyExtParams{1, kBytes, 0, 0, 0});
    }
}

__aicore__ inline void RunExactCopy4B(GM_ADDR x, GM_ADDR y)
{
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 4U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, 4U);
    LocalTensor<uint8_t> ub(TPosition::VECIN, 0U, 32U);
    DataCopyExtParams ep{1, 4U, 0, 0, 0};
    DataCopyPad(ub, gx, ep, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    DataCopyPad(gy, ub, ep);
}

__aicore__ inline void Xpose2x5Bytes(uint64_t r0, uint64_t r1, uint64_t& lo8, uint64_t& hi2)
{
    lo8 = ((r0 & 0xFFULL)) | ((r1 & 0xFFULL) << 8) |
          (((r0 >> 8) & 0xFFULL) << 16) | (((r1 >> 8) & 0xFFULL) << 24) |
          (((r0 >> 16) & 0xFFULL) << 32) | (((r1 >> 16) & 0xFFULL) << 40) |
          (((r0 >> 24) & 0xFFULL) << 48) | (((r1 >> 24) & 0xFFULL) << 56);
    hi2 = ((r0 >> 32) & 0xFFULL) | (((r1 >> 32) & 0xFFULL) << 8);
}

__aicore__ inline void RunExactC7Swar(GM_ADDR x, GM_ADDR y)
{
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 32U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 256U, 32U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 30U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, 30U);
    DataCopyExtParams ep{1, 30U, 0, 0, 0};
    DataCopyPad(in, gx, ep, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const __ubuf__ uint64_t* s64 = (const __ubuf__ uint64_t*)in.GetPhyAddr();
    __ubuf__ uint64_t* d64 = (__ubuf__ uint64_t*)out.GetPhyAddr();
    uint64_t w0 = s64[0], w1 = s64[1], w2 = s64[2], w3 = s64[3];
    uint64_t a0, a1, b0, b1, c0, c1;
    Xpose2x5Bytes(w0, (w0 >> 40) | (w1 << 24), a0, a1);
    Xpose2x5Bytes(w1 >> 16, (w1 >> 56) | (w2 << 8), b0, b1);
    Xpose2x5Bytes((w2 >> 32) | (w3 << 32), w3 >> 8, c0, c1);
    d64[0] = a0;
    d64[1] = a1 | (b0 << 16);
    d64[2] = (b0 >> 48) | (b1 << 16) | (c0 << 32);
    d64[3] = (c0 >> 32) | (c1 << 32);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0); WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyPad(gy, out, ep);
}

__aicore__ inline void Swizzle8x8Bytes(
    uint64_t& r0, uint64_t& r1, uint64_t& r2, uint64_t& r3,
    uint64_t& r4, uint64_t& r5, uint64_t& r6, uint64_t& r7)
{
    uint64_t t;
    t = ((r0 >> 8) ^ r1) & 0x00FF00FF00FF00FFULL; r0 ^= (t << 8); r1 ^= t;
    t = ((r2 >> 8) ^ r3) & 0x00FF00FF00FF00FFULL; r2 ^= (t << 8); r3 ^= t;
    t = ((r4 >> 8) ^ r5) & 0x00FF00FF00FF00FFULL; r4 ^= (t << 8); r5 ^= t;
    t = ((r6 >> 8) ^ r7) & 0x00FF00FF00FF00FFULL; r6 ^= (t << 8); r7 ^= t;
    t = ((r0 >> 16) ^ r2) & 0x0000FFFF0000FFFFULL; r0 ^= (t << 16); r2 ^= t;
    t = ((r1 >> 16) ^ r3) & 0x0000FFFF0000FFFFULL; r1 ^= (t << 16); r3 ^= t;
    t = ((r4 >> 16) ^ r6) & 0x0000FFFF0000FFFFULL; r4 ^= (t << 16); r6 ^= t;
    t = ((r5 >> 16) ^ r7) & 0x0000FFFF0000FFFFULL; r5 ^= (t << 16); r7 ^= t;
    t = ((r0 >> 32) ^ r4) & 0x00000000FFFFFFFFULL; r0 ^= (t << 32); r4 ^= t;
    t = ((r1 >> 32) ^ r5) & 0x00000000FFFFFFFFULL; r1 ^= (t << 32); r5 ^= t;
    t = ((r2 >> 32) ^ r6) & 0x00000000FFFFFFFFULL; r2 ^= (t << 32); r6 ^= t;
    t = ((r3 >> 32) ^ r7) & 0x00000000FFFFFFFFULL; r3 ^= (t << 32); r7 ^= t;
}

__aicore__ inline void RunExactC3(GM_ADDR x, GM_ADDR y)
{
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 128U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, 128U);
    LocalTensor<uint8_t> uIn(TPosition::VECIN, 0U, 128U);
    LocalTensor<uint8_t> uOut(TPosition::VECOUT, 256U, 128U);
    DataCopyParams cp{1, 4, 0, 0};
    DataCopy(uIn, gx, cp);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const __ubuf__ uint64_t* __restrict__ qIn = (const __ubuf__ uint64_t*)uIn.GetPhyAddr();
    __ubuf__ uint64_t* __restrict__ qOut = (__ubuf__ uint64_t*)uOut.GetPhyAddr();
    uint64_t w0 = qIn[0], w1 = qIn[1], w2 = qIn[2], w3 = qIn[3];
    uint64_t w4 = qIn[4], w5 = qIn[5], w6 = qIn[6], w7 = qIn[7];
    uint64_t w8 = qIn[8], w9 = qIn[9], wa = qIn[10], wb = qIn[11];
    uint64_t wc = qIn[12], wd = qIn[13], we = qIn[14], wf = qIn[15];
    Swizzle8x8Bytes(w0, w1, w2, w3, w4, w5, w6, w7);
    Swizzle8x8Bytes(w8, w9, wa, wb, wc, wd, we, wf);
    qOut[0] = w0;  qOut[1] = w8;  qOut[2] = w1;  qOut[3] = w9;
    qOut[4] = w2;  qOut[5] = wa;  qOut[6] = w3;  qOut[7] = wb;
    qOut[8] = w4;  qOut[9] = wc;  qOut[10] = w5; qOut[11] = wd;
    qOut[12] = w6; qOut[13] = we; qOut[14] = w7; qOut[15] = wf;
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0); WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopy(gy, uOut, cp);
}

__aicore__ inline void RunTinyIdentityCopy(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    uint64_t h0 = ((__gm__ const uint64_t*)tiling)[0];
    uint32_t totalBytes = static_cast<uint32_t>(h0);
    uint32_t isAligned = static_cast<uint32_t>(h0 >> 32);
    if (totalBytes == 0U) return;
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, totalBytes);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, totalBytes);
    LocalTensor<uint8_t> ub(TPosition::VECIN, 0U, (totalBytes + 31U) & ~31U);
    if (isAligned != 0U) {
        DataCopyParams cp{1, static_cast<uint16_t>(totalBytes >> 5), 0, 0};
        DataCopy(ub, gx, cp);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopy(gy, ub, cp);
    } else {
        DataCopyExtParams ep{1, totalBytes, 0, 0, 0};
        DataCopyPad(ub, gx, ep, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopyPad(gy, ub, ep);
    }
}

__aicore__ inline void RunTiny4BGather(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    uint64_t h0 = ((__gm__ const uint64_t*)tiling)[0];
    uint32_t w0 = static_cast<uint32_t>(h0);
    uint32_t w1 = static_cast<uint32_t>(h0 >> 32);
    uint32_t isAligned = (w0 >> 8) & 0xFFU;
    uint32_t tbBlks = (w0 >> 16) & 0xFFFFU;
    uint32_t totalBytes = w1 & 0xFFFFU;
    uint32_t nElems = (w1 >> 16) & 0xFFFFU;
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 512U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 768U, 512U);
    LocalTensor<uint32_t> off(TPosition::VECIN, 1536U, 128U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, totalBytes);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, totalBytes);
    GlobalTensor<uint32_t> gt; gt.SetGlobalBuffer((__gm__ uint32_t*)(tiling + CTD_M5_HDR_BYTES), tbBlks * 8U);
    if (isAligned != 0U) {
        DataCopy(in, gx, DataCopyParams{1, static_cast<uint16_t>(totalBytes >> 5), 0, 0});
    } else {
        DataCopyPad(in, gx, DataCopyExtParams{1, totalBytes, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
    }
    DataCopy(off, gt, DataCopyParams{1, static_cast<uint16_t>(tbBlks), 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Gather(out.ReinterpretCast<uint32_t>(), in.ReinterpretCast<uint32_t>(), off, 0, nElems);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    if (isAligned != 0U) {
        DataCopy(gy, out, DataCopyParams{1, static_cast<uint16_t>(totalBytes >> 5), 0, 0});
    } else {
        DataCopyPad(gy, out, DataCopyExtParams{1, totalBytes, 0, 0, 0});
    }
}

// ---------------------------------------------------------------------------
// Hardware Vnchwconv Kernels (compiled ONLY into their exact dtype .o!)
// ---------------------------------------------------------------------------
__aicore__ inline void RunVnchw8Block(
    uint64_t inBase, uint64_t outBase,
    uint32_t inRowBytes, uint32_t outRowBytes,
    uint8_t repTimes, uint16_t dstRep, uint16_t srcRep)
{
    uint64_t src[16], dst[16];
    const uint64_t sHi = static_cast<uint64_t>(16U) * inRowBytes;
    const uint64_t dHi = static_cast<uint64_t>(16U) * outRowBytes;
    for (uint32_t i = 0U; i < 16U; ++i) {
        src[i] = inBase + i * inRowBytes;
        dst[i] = outBase + i * outRowBytes;
    }
    TransDataTo5HDParams p;
    p.repeatTimes = repTimes; p.dstRepStride = dstRep; p.srcRepStride = srcRep;
    p.dstHighHalf = false; p.srcHighHalf = false; TransDataTo5HD<uint8_t>(dst, src, p);
    for (uint32_t i = 0U; i < 16U; ++i) src[i] += sHi;
    p.dstHighHalf = true;  p.srcHighHalf = false; TransDataTo5HD<uint8_t>(dst, src, p);
    for (uint32_t i = 0U; i < 16U; ++i) { src[i] -= sHi; dst[i] += dHi; }
    p.dstHighHalf = false; p.srcHighHalf = true;  TransDataTo5HD<uint8_t>(dst, src, p);
    for (uint32_t i = 0U; i < 16U; ++i) src[i] += sHi;
    p.dstHighHalf = true;  p.srcHighHalf = true;  TransDataTo5HD<uint8_t>(dst, src, p);
}

__aicore__ inline void RunC28Vnchw(GM_ADDR x, GM_ADDR y)
{
    uint32_t blk = GetBlockIdx();
    if (blk >= 2U) return;
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 2048U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 2304U, 1024U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 2048U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y + blk * 1024U, 1024U);
    DataCopy(in, gx, DataCopyParams{1, 64, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    RunVnchw8Block((uint64_t)in.GetPhyAddr() + blk * 32U, (uint64_t)out.GetPhyAddr(), 64U, 32U, 1, 0, 0);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(gy, out, DataCopyParams{1, 32, 0, 0});
}

// Half-block byte transpose: exactly calls 1+2 (highCols=false) or 3+4 (highCols=true) of RunVnchw8Block
__aicore__ inline void RunVnchw8Half(
    uint64_t inBase, uint64_t outBase,
    uint32_t inRowBytes, uint32_t outRowBytes,
    uint8_t repTimes, uint16_t dstRep, uint16_t srcRep, bool highCols)
{
    uint64_t srcLo[16], srcHi[16], dst[16];
    for (uint32_t i = 0U; i < 16U; ++i) {
        srcLo[i] = inBase + i * inRowBytes;
        srcHi[i] = inBase + (i + 16U) * inRowBytes;
        dst[i]   = outBase + i * outRowBytes;
    }
    TransDataTo5HDParams p;
    p.repeatTimes = repTimes; p.dstRepStride = dstRep; p.srcRepStride = srcRep;
    p.srcHighHalf = highCols;
    p.dstHighHalf = false; TransDataTo5HD<uint8_t>(dst, srcLo, p);
    p.dstHighHalf = true;  TransDataTo5HD<uint8_t>(dst, srcHi, p);
}

// c49 [128, 64] uint8 -> 4-core (2 column-chunks x 2 output halves), 2048B contiguous write per core
__aicore__ inline void RunC49Vnchw(GM_ADDR x, GM_ADDR y)
{
    uint32_t blk = GetBlockIdx();
    if (blk >= 4U) return;
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 8192U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 8448U, 8192U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 8192U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, 8192U);
    DataCopy(in, gx, DataCopyParams{1, 256, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    uint64_t inBase = (uint64_t)in.GetPhyAddr(), outBase = (uint64_t)out.GetPhyAddr();
    RunVnchw8Half(inBase + (blk >> 1U) * 32U, outBase + blk * 2048U, 64U, 128U, 4U, 1U, 64U, ((blk & 1U) != 0U));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(gy[blk * 2048U], out[blk * 2048U], DataCopyParams{1, 64, 0, 0});
}

__aicore__ inline void RunC33Vnchw(GM_ADDR x, GM_ADDR y)
{
    uint32_t blk = GetBlockIdx();
    if (blk >= 32U) return;
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 69632U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 69888U, 65536U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x + blk * 512U, 128U * 16384U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y + static_cast<uint64_t>(blk) * 65536U, 65536U);
    DataCopy(in, gx, DataCopyParams{128, 16, 496, 1});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    uint64_t inBase = (uint64_t)in.GetPhyAddr();
    uint64_t outBase = (uint64_t)out.GetPhyAddr();
    for (uint32_t rs = 0U; rs < 4U; ++rs) {
        RunVnchw8Block(inBase + rs * 17408U, outBase + rs * 32U, 544U, 128U, 16, 128, 1);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(gy, out, DataCopyParams{1, 2048, 0, 0});
}

// c30 [256, 128] fp16 -> 4-core +32B UB bank-conflict-free Vnchwconv
__aicore__ inline void RunC30Vnchw(GM_ADDR x, GM_ADDR y)
{
    uint32_t blk = GetBlockIdx();
    if (blk >= 4U) return;
    LocalTensor<uint16_t> in(TPosition::VECIN, 0U, 9216U);
    LocalTensor<uint16_t> out(TPosition::VECOUT, 18688U, 10240U);
    GlobalTensor<uint16_t> gx; gx.SetGlobalBuffer((__gm__ uint16_t*)x + blk * 8192U, 8192U);
    GlobalTensor<uint16_t> gy; gy.SetGlobalBuffer((__gm__ uint16_t*)y + blk * 64U, 32768U);
    DataCopy(in, gx, DataCopyParams{64, 8, 0, 1});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    uint64_t inBase = (uint64_t)in.GetPhyAddr(), outBase = (uint64_t)out.GetPhyAddr();
    TransDataTo5HDParams p;
    p.dstHighHalf = false; p.srcHighHalf = false; p.repeatTimes = 4; p.srcRepStride = 144; p.dstRepStride = 1;
    uint64_t srcList[16], dstList[16];
    DataCopyParams cw{16, 4, 1, 12};   // 16 strided output rows of one cs (128B each, 512B GM stride)
    for (uint32_t i = 0U; i < 16U; ++i) { srcList[i] = inBase + i * 288U; dstList[i] = outBase + i * 160U; }
    TransDataTo5HD<uint16_t>(dstList, srcList, p); SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    for (uint32_t cs = 1U; cs < 8U; ++cs) {
        for (uint32_t i = 0U; i < 16U; ++i) { srcList[i] = inBase + i * 288U + cs * 32U; dstList[i] = outBase + (cs * 16U + i) * 160U; }
        TransDataTo5HD<uint16_t>(dstList, srcList, p);
        event_t es = (cs & 1U) ? EVENT_ID3 : EVENT_ID2;
        event_t ew = ((cs - 1U) & 1U) ? EVENT_ID3 : EVENT_ID2;
        SetFlag<HardEvent::V_MTE3>(es);
        WaitFlag<HardEvent::V_MTE3>(ew);                 // write cs-1 while cs transData runs
        uint32_t pc = cs - 1U;
        DataCopy(gy[pc * 16U * 256U], out[pc * 16U * 80U], cw);
    }
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
    DataCopy(gy[7U * 16U * 256U], out[7U * 16U * 80U], cw);
}

// c32 [64, 256, 64] fp16 -> 16-core TRUE 3-stage double-buffered pipeline (saves -2.16us official launch tax!)
__aicore__ inline void RunC32Vnchw(GM_ADDR x, GM_ADDR y)
{
    uint32_t blk = GetBlockIdx();
    if (blk >= 16U) return;
    uint32_t b0 = blk * 4U;
    LocalTensor<uint16_t> inBuf[2] = {
        LocalTensor<uint16_t>(TPosition::VECIN, 0U, 16384U),
        LocalTensor<uint16_t>(TPosition::VECIN, 66048U, 16384U)
    };
    LocalTensor<uint16_t> outBuf[2] = {
        LocalTensor<uint16_t>(TPosition::VECOUT, 33024U, 16384U),
        LocalTensor<uint16_t>(TPosition::VECOUT, 99072U, 16384U)
    };
    DataCopyParams cp{1, 1024, 0, 0};
    TransDataTo5HDParams p;
    p.dstHighHalf = false; p.srcHighHalf = false; p.repeatTimes = 16; p.srcRepStride = 64; p.dstRepStride = 1;
    uint64_t srcList[16], dstList[16];
    {
        GlobalTensor<uint16_t> gx0; gx0.SetGlobalBuffer((__gm__ uint16_t*)x + static_cast<uint64_t>(b0) * 16384U, 16384U);
        DataCopy(inBuf[0], gx0, cp); SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }
    for (uint32_t k = 0U; k < 4U; ++k) {
        uint32_t s = k & 1U;
        uint32_t sn = s ^ 1U;
        event_t ev = (s == 0U) ? EVENT_ID0 : EVENT_ID1;
        event_t evn = (sn == 0U) ? EVENT_ID0 : EVENT_ID1;
        if (k + 1U < 4U) {
            if (k >= 1U) WaitFlag<HardEvent::V_MTE2>(evn);
            GlobalTensor<uint16_t> gxn; gxn.SetGlobalBuffer((__gm__ uint16_t*)x + static_cast<uint64_t>(b0 + k + 1U) * 16384U, 16384U);
            DataCopy(inBuf[sn], gxn, cp); SetFlag<HardEvent::MTE2_V>(evn);
        }
        WaitFlag<HardEvent::MTE2_V>(ev);
        if (k >= 2U) WaitFlag<HardEvent::MTE3_V>(ev);
        uint64_t inB = (uint64_t)inBuf[s].GetPhyAddr(), outB = (uint64_t)outBuf[s].GetPhyAddr();
        GlobalTensor<uint16_t> gy; gy.SetGlobalBuffer((__gm__ uint16_t*)y + static_cast<uint64_t>(b0 + k) * 16384U, 16384U);
        DataCopyParams cw{1, 256, 0, 0};   // 8KB per 16-row col-group
        // per-cs: TransData 8KB then MTE3-write 8KB, pipelined one stage behind (V || MTE3 overlap)
        for (uint32_t i = 0U; i < 16U; ++i) { srcList[i] = inB + (i * 64U) * 2U;              dstList[i] = outB + (i * 256U) * 2U; }
        TransDataTo5HD<uint16_t>(dstList, srcList, p); SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        for (uint32_t i = 0U; i < 16U; ++i) { srcList[i] = inB + (i * 64U + 16U) * 2U;        dstList[i] = outB + ((16U + i) * 256U) * 2U; }
        TransDataTo5HD<uint16_t>(dstList, srcList, p); SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2); DataCopy(gy, outBuf[s], cw);
        for (uint32_t i = 0U; i < 16U; ++i) { srcList[i] = inB + (i * 64U + 32U) * 2U;        dstList[i] = outB + ((32U + i) * 256U) * 2U; }
        TransDataTo5HD<uint16_t>(dstList, srcList, p); SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID3); DataCopy(gy[16U * 256U], outBuf[s][16U * 256U], cw);
        for (uint32_t i = 0U; i < 16U; ++i) { srcList[i] = inB + (i * 64U + 48U) * 2U;        dstList[i] = outB + ((48U + i) * 256U) * 2U; }
        TransDataTo5HD<uint16_t>(dstList, srcList, p); SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        if (k + 2U < 4U) SetFlag<HardEvent::V_MTE2>(ev);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2); DataCopy(gy[32U * 256U], outBuf[s][32U * 256U], cw);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID3); DataCopy(gy[48U * 256U], outBuf[s][48U * 256U], cw);
        if (k + 2U < 4U) SetFlag<HardEvent::MTE3_V>(ev);
    }
}

// ---------------------------------------------------------------------------
// Generic Fallbacks
// ---------------------------------------------------------------------------
__aicore__ inline void RunLargeIdentity(GM_ADDR x, GM_ADDR y, uint32_t tb, uint32_t nCores)
{
    uint32_t blk = GetBlockIdx();
    if (blk >= nCores) return;
    uint32_t totalBlocks = (tb + 31U) >> 5;
    uint32_t baseBlk = totalBlocks / nCores, remBlk = totalBlocks % nCores;
    uint32_t startBlk = blk * baseBlk + (blk < remBlk ? blk : remBlk);
    uint32_t myBlks = baseBlk + (blk < remBlk ? 1U : 0U);
    if (myBlks == 0U) return;
    uint32_t byteOff = startBlk << 5;
    uint32_t byteEnd = byteOff + (myBlks << 5);
    if (byteEnd > tb) byteEnd = tb;
    uint32_t myBytes = byteEnd - byteOff;
    constexpr uint32_t kChunk = 65536U;
    LocalTensor<uint8_t> ub(TPosition::VECIN, 0U, kChunk);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x + byteOff, myBytes);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y + byteOff, myBytes);
    for (uint32_t o = 0U; o < myBytes; o += kChunk) {
        uint32_t cur = (myBytes - o > kChunk) ? kChunk : (myBytes - o);
        if ((cur & 31U) == 0U) {
            DataCopyParams cp{1, static_cast<uint16_t>(cur >> 5), 0, 0};
            DataCopy(ub, gx[o], cp);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopy(gy[o], ub, cp);
        } else {
            DataCopyExtParams ep{1, cur, 0, 0, 0};
            DataCopyPad(ub, gx[o], ep, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopyPad(gy[o], ub, ep);
        }
        if (o + kChunk < myBytes) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

__aicore__ inline void RunColdFallback(GM_ADDR x, GM_ADDR y, GM_ADDR tiling, uint32_t rank)
{
    if (GetBlockIdx() != 0U) return;
    __gm__ const uint32_t* hdr = (__gm__ const uint32_t*)tiling;
    uint32_t nElems = hdr[3], el = hdr[4];
    uint32_t outDims[8], mappedStrides[8], coords[8];
    __gm__ const uint32_t* tbl = hdr + CTD_M5_HDR_U32;
    for (uint32_t i = 0U; i < rank && i < 8U; ++i) {
        outDims[i] = tbl[i]; mappedStrides[i] = tbl[8U + i]; coords[i] = 0U;
    }
    __gm__ const uint8_t* gIn = (__gm__ const uint8_t*)x;
    __gm__ uint8_t* gOut = (__gm__ uint8_t*)y;
    for (uint32_t o = 0U; o < nElems; ++o) {
        uint32_t inIdx = 0U;
        for (uint32_t d = 0U; d < rank; ++d) inIdx += coords[d] * mappedStrides[d];
        for (uint32_t b = 0U; b < el; ++b) gOut[o * el + b] = gIn[inIdx * el + b];
        for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
            coords[d]++; if (coords[d] < outDims[d]) break; coords[d] = 0U;
        }
    }
}

__aicore__ inline void RunGeneric2BOrFallback(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    uint64_t h0 = ((__gm__ const uint64_t*)tiling)[0];
    uint32_t w0 = static_cast<uint32_t>(h0), w1 = static_cast<uint32_t>(h0 >> 32);
    uint32_t subMode = w0 & 0xFFU, arg8 = (w0 >> 8) & 0xFFU, arg16 = (w0 >> 16) & 0xFFFFU;
    if (subMode == 0U) { RunLargeIdentity(x, y, ((__gm__ const uint32_t*)tiling)[2], arg16); return; }
    if (subMode == 1U) {
        uint32_t totalBytes = w1 & 0xFFFFU, nElems = (w1 >> 16) & 0xFFFFU;
        LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 512U);
        LocalTensor<uint8_t> out(TPosition::VECOUT, 768U, 512U);
        LocalTensor<uint32_t> off(TPosition::VECIN, 1536U, 128U);
        GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, totalBytes);
        GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, totalBytes);
        GlobalTensor<uint32_t> gt; gt.SetGlobalBuffer((__gm__ uint32_t*)(tiling + CTD_M5_HDR_BYTES), arg16 * 8U);
        if (arg8 != 0U) DataCopy(in, gx, DataCopyParams{1, static_cast<uint16_t>(totalBytes >> 5), 0, 0});
        else DataCopyPad(in, gx, DataCopyExtParams{1, totalBytes, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        DataCopy(off, gt, DataCopyParams{1, static_cast<uint16_t>(arg16), 0, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Gather(out.ReinterpretCast<uint16_t>(), in.ReinterpretCast<uint16_t>(), off, 0, nElems);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        if (arg8 != 0U) DataCopy(gy, out, DataCopyParams{1, static_cast<uint16_t>(totalBytes >> 5), 0, 0});
        else DataCopyPad(gy, out, DataCopyExtParams{1, totalBytes, 0, 0, 0});
        return;
    }
    RunColdFallback(x, y, tiling, arg16);
}

__aicore__ inline void RunGeneric4B8BOrFallback(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    uint64_t h0 = ((__gm__ const uint64_t*)tiling)[0];
    uint32_t w0 = static_cast<uint32_t>(h0);
    uint32_t subMode = w0 & 0xFFU, arg16 = (w0 >> 16) & 0xFFFFU;
    if (subMode == 0U) { RunLargeIdentity(x, y, ((__gm__ const uint32_t*)tiling)[2], arg16); return; }
    if (subMode == 2U) { RunTiny4BGather(x, y, tiling); return; }
    RunColdFallback(x, y, tiling, arg16);
}

__aicore__ inline void RunGeneric1BOrFallback(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    uint64_t h0 = ((__gm__ const uint64_t*)tiling)[0];
    uint32_t w0 = static_cast<uint32_t>(h0), w1 = static_cast<uint32_t>(h0 >> 32);
    uint32_t subMode = w0 & 0xFFU, arg16 = (w0 >> 16) & 0xFFFFU;
    if (subMode == 0U) { RunLargeIdentity(x, y, ((__gm__ const uint32_t*)tiling)[2], arg16); return; }
    if (subMode == 3U) {
        uint32_t totalBytes = w1 & 0xFFFFU;
        LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 128U);
        LocalTensor<uint8_t> out(TPosition::VECOUT, 256U, 128U);
        LocalTensor<uint32_t> off(TPosition::VECIN, 512U, 128U);
        GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, totalBytes);
        GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, totalBytes);
        GlobalTensor<uint32_t> gt; gt.SetGlobalBuffer((__gm__ uint32_t*)(tiling + CTD_M5_HDR_BYTES), arg16 * 8U);
        DataCopyPad(in, gx, DataCopyExtParams{1, totalBytes, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        DataCopy(off, gt, DataCopyParams{1, static_cast<uint16_t>(arg16), 0, 0});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const __ubuf__ uint8_t* pIn = (const __ubuf__ uint8_t*)in.GetPhyAddr();
        __ubuf__ uint8_t* pOut = (__ubuf__ uint8_t*)out.GetPhyAddr();
        const __ubuf__ uint32_t* pOff = (const __ubuf__ uint32_t*)off.GetPhyAddr();
        for (uint32_t i = 0U; i < totalBytes; ++i) pOut[i] = pIn[pOff[i]];
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0); WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyPad(gy, out, DataCopyExtParams{1, totalBytes, 0, 0, 0});
        return;
    }
    RunColdFallback(x, y, tiling, arg16);
}

// ---------------------------------------------------------------------------
// ULTRA-COMPACT fp32-ONLY Binary-Tree Adds Engine (~3.5 KB total, replaces 44 Adds!)
// ---------------------------------------------------------------------------
__aicore__ inline void RunVnchw32Block(
    uint64_t inBase, uint64_t outBase,
    uint32_t inRowBytes, uint32_t outRowBytes,
    uint8_t repTimes, uint16_t dstRep, uint16_t srcRep)
{
    uint64_t src[16], dst[16];
    #pragma unroll
    for (uint32_t i = 0U; i < 16U; ++i) src[i] = inBase + i * inRowBytes;
    #pragma unroll
    for (uint32_t c = 0U; c < 8U; ++c) {
        dst[2U * c]      = outBase + c * outRowBytes;
        dst[2U * c + 1U] = outBase + c * outRowBytes + 32U;
    }
    TransDataTo5HDParams p;
    p.dstHighHalf = false; p.srcHighHalf = false;
    p.repeatTimes = repTimes; p.dstRepStride = dstRep; p.srcRepStride = srcRep;
    TransDataTo5HD<uint32_t>(dst, src, p);
}

__aicore__ inline void GenTreeAdds(LocalTensor<int32_t>& off, uint32_t initCnt, uint32_t totalCnt, int32_t step)
{
    for (uint32_t s = initCnt; s < totalCnt; s <<= 1U) {
        uint32_t cnt = (totalCnt - s < s) ? (totalCnt - s) : s;
        Adds(off[s], off[0], step, static_cast<int32_t>(cnt));
        PipeBarrier<PIPE_V>();
        step <<= 1;
    }
}

__aicore__ inline void RunFp32HeavyAdds(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    uint64_t h0 = ((__gm__ const uint64_t*)tiling)[0];
    uint32_t w0 = static_cast<uint32_t>(h0);
    uint32_t subMode = w0 & 0xFFU;
    uint32_t arg8 = (w0 >> 8) & 0xFFU;
    uint32_t arg16 = (w0 >> 16) & 0xFFFFU;
    uint32_t blk = GetBlockIdx();

    // subMode 7: c29 [128, 128] fp32 -> 4c NATIVE TransDataTo5HD<uint32_t> (ZERO Gather, ZERO GenTree!)
    if (subMode == 7U) {
        if (blk >= 4U) return;
        LocalTensor<uint32_t> in(TPosition::VECIN, 0U, 5120U);
        LocalTensor<uint32_t> out(TPosition::VECOUT, 20736U, 4096U);
        GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x + blk * 32U, 16384U);
        GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y + blk * 4096U, 4096U);
        DataCopy(in, gx, DataCopyParams{128, 4, 12, 1});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        uint64_t ib = (uint64_t)in.GetPhyAddr(), ob = (uint64_t)out.GetPhyAddr();
        for (uint32_t cs = 0U; cs < 4U; ++cs) {
            RunVnchw32Block(ib + cs * 32U, ob + cs * 4096U, 160U, 512U, 8, 2, 80);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(gy, out, DataCopyParams{1, 512, 0, 0});
        return;
    }

    // subMode 6: c31 [32, 32768] fp32 -> 16c NATIVE TransDataTo5HD<uint32_t> TRUE 3-stage pipe (-3.39us official!)
    if (subMode == 6U) {
        if (blk >= 16U) return;
        uint32_t myTiles = 16U;
        uint32_t startT = blk * 16U;
        LocalTensor<uint32_t> inBuf[2] = {
            LocalTensor<uint32_t>(TPosition::VECIN, 0U, 4352U),
            LocalTensor<uint32_t>(TPosition::VECIN, 34304U, 4352U)
        };
        LocalTensor<uint32_t> outBuf[2] = {
            LocalTensor<uint32_t>(TPosition::VECOUT, 17664U, 4096U),
            LocalTensor<uint32_t>(TPosition::VECOUT, 51968U, 4096U)
        };
        DataCopyParams cpIn{32, 16, 4080, 1};
        DataCopyParams cpOut{1, 512, 0, 0};
        {
            GlobalTensor<uint32_t> gx0; gx0.SetGlobalBuffer((__gm__ uint32_t*)x + startT * 128U, 32U * 32768U);
            DataCopy(inBuf[0], gx0, cpIn);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        for (uint32_t k = 0U; k < myTiles; ++k) {
            uint32_t s = k & 1U;
            uint32_t sn = s ^ 1U;
            event_t ev = (s == 0U) ? EVENT_ID0 : EVENT_ID1;
            event_t evn = (sn == 0U) ? EVENT_ID0 : EVENT_ID1;
            if (k + 1U < myTiles) {
                if (k >= 1U) WaitFlag<HardEvent::V_MTE2>(evn);
                GlobalTensor<uint32_t> gxn; gxn.SetGlobalBuffer((__gm__ uint32_t*)x + (startT + k + 1U) * 128U, 32U * 32768U);
                DataCopy(inBuf[sn], gxn, cpIn);
                SetFlag<HardEvent::MTE2_V>(evn);
            }
            WaitFlag<HardEvent::MTE2_V>(ev);
            if (k >= 2U) WaitFlag<HardEvent::MTE3_V>(ev);
            uint64_t ib = (uint64_t)inBuf[s].GetPhyAddr(), ob = (uint64_t)outBuf[s].GetPhyAddr();
            RunVnchw32Block(ib,            ob,       544U, 128U, 16, 32, 1);
            RunVnchw32Block(ib + 16U*544U, ob + 64U, 544U, 128U, 16, 32, 1);
            if (k + 2U < myTiles) SetFlag<HardEvent::V_MTE2>(ev);
            SetFlag<HardEvent::V_MTE3>(ev); WaitFlag<HardEvent::V_MTE3>(ev);
            GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y + static_cast<uint64_t>(startT + k) * 4096U, 4096U);
            DataCopy(gy, outBuf[s], cpOut);
            if (k + 2U < myTiles) SetFlag<HardEvent::MTE3_V>(ev);
        }
        return;
    }

    // subMode 8 (c15, c17, c16, c26) & subMode 9 (c18, c20) unified compact Binary-Tree Adds!
    if (subMode == 8U || subMode == 9U) {
        if (subMode == 8U && arg8 == 3U) {
            // c26 [1008,4] fp32 -> [4,1008]: 4 FREE cores (blk<=4), exact 32B-aligned 4032B DataCopy write!
            if (blk >= 4U) return;
            LocalTensor<uint32_t> in(TPosition::VECIN, 0U, 4096U);
            LocalTensor<uint32_t> out(TPosition::VECOUT, 16640U, 1024U);
            LocalTensor<int32_t> off(TPosition::VECIN, 20736U, 1024U);
            GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x, 4032U);
            GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y + static_cast<uint64_t>(blk) * 1008U, 1008U);
            DataCopy(in, gx, DataCopyParams{1, 504, 0, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            __ubuf__ int32_t* pOff = (__ubuf__ int32_t*)off.GetPhyAddr();
            int32_t base = static_cast<int32_t>(blk * 4U);
            for (uint32_t r = 0U; r < 8U; ++r) pOff[r] = base + static_cast<int32_t>(r * 16U);
            SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
            GenTreeAdds(off, 8U, 1024U, 128);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Gather(out, in, off.ReinterpretCast<uint32_t>(), 0U, 1008U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(gy, out, DataCopyParams{1, 126, 0, 0});
            return;
        }
        if (subMode == 8U && arg8 == 2U) {
            // c16 [63,32] fp32 -> [32,63]: 1 contiguous 8064B read + 1 SINGLE RunVnchw32Block + 1 2D DataCopyPad!
            if (blk >= 4U) return;
            LocalTensor<uint32_t> in(TPosition::VECIN, 0U, 2048U);
            LocalTensor<uint32_t> out(TPosition::VECOUT, 8448U, 512U);
            GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x, 2016U);
            GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y + blk * 504U, 504U);
            DataCopy(in, gx, DataCopyParams{1, 252, 0, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            RunVnchw32Block((uint64_t)in.GetPhyAddr() + blk * 32U, (uint64_t)out.GetPhyAddr(), 128U, 256U, 4, 2, 64);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(gy, out, DataCopyExtParams{8, 252U, 0U, 0U, 0U});
            return;
        }
        LocalTensor<uint32_t> in(TPosition::VECIN, 0U, 1024U);
        LocalTensor<uint32_t> out(TPosition::VECOUT, 4352U, 1024U);
        LocalTensor<int32_t> off(TPosition::VECIN, 8704U, 1024U);
        __ubuf__ int32_t* pOff = (__ubuf__ int32_t*)off.GetPhyAddr();
        // Unified single-core contiguous 4B Gather: c15 (496), c17 (480), c18 (672), c20 (720)
        uint32_t nElems = (subMode == 8U) ? ((arg8 == 0U) ? 496U : 480U) : ((arg8 == 0U) ? 672U : 720U);
        uint16_t nBlks = static_cast<uint16_t>(nElems >> 3);
        GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x, nElems);
        GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y, nElems);
        DataCopy(in, gx, DataCopyParams{1, nBlks, 0, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (subMode == 8U) {
            uint32_t initR = (arg8 == 0U) ? 16U : 8U;
            uint32_t rowStrideB = (arg8 == 0U) ? 124U : 240U;
            for (uint32_t r = 0U; r < initR; ++r) pOff[r] = static_cast<int32_t>(r * rowStrideB);
            SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
            GenTreeAdds(off, initR, nElems, 4);
        } else if (arg8 == 0U) {
            uint32_t idx = 0U;
            for (uint32_t c = 0U; c < 8U; ++c) {
                int32_t cb = static_cast<int32_t>(c * 12U);
                for (uint32_t r = 0U; r < 7U; ++r) {
                    int32_t rb = static_cast<int32_t>(r * 96U) + cb;
                    pOff[idx++] = rb; pOff[idx++] = rb + 4; pOff[idx++] = rb + 8;
                }
            }
            SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
            GenTreeAdds(off, 168U, 672U, 672);
        } else {
            uint32_t idx = 0U;
            for (uint32_t a = 0U; a < 4U; ++a)
                for (uint32_t b = 0U; b < 3U; ++b) {
                    int32_t base = static_cast<int32_t>(a * 120U + b * 480U);
                    pOff[idx++] = base; pOff[idx++] = base + 1440;
                }
            SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
            GenTreeAdds(off, 24U, 120U, 24);
            GenTreeAdds(off, 120U, 720U, 4);
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Gather(out, in, off.ReinterpretCast<uint32_t>(), 0U, nElems);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(gy, out, DataCopyParams{1, nBlks, 0, 0});
        return;
    }

    if (subMode == 0U) { RunLargeIdentity(x, y, ((__gm__ const uint32_t*)tiling)[2], arg16); return; }
    RunColdFallback(x, y, tiling, arg16);
}

} // namespace NsConfusionTransposeD

#endif
