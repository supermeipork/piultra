/*!
 * \file confusion_transpose_d_infershape.cpp
 * \brief ConfusionTransposeD 算子形状推导实现
 *
 * transpose_first=true : y = x.permute(perm).reshape(shape) -> 输出形状 = shape 属性
 * transpose_first=false: y = x.reshape(shape).permute(perm) -> 输出形状 = [shape[perm[k]]]
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeConfusionTransposeD(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* yShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto permVec = attrs->GetListInt(0);
    auto shapeVec = attrs->GetListInt(1);
    auto transFirstPtr = attrs->GetBool(2);
    if (permVec == nullptr || shapeVec == nullptr || transFirstPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const bool transFirst = *transFirstPtr;
    const size_t permLen = permVec->GetSize();
    const size_t shapeLen = shapeVec->GetSize();
    const int64_t* permData = permVec->GetData();
    const int64_t* shapeData = shapeVec->GetData();

    gert::Shape out;
    out.SetDimNum(shapeLen);
    if (transFirst) {
        for (size_t i = 0; i < shapeLen; i++) {
            out.SetDim(i, shapeData[i]);
        }
    } else {
        for (size_t i = 0; i < shapeLen; i++) {
            if (permData[i] < 0 || static_cast<size_t>(permData[i]) >= shapeLen) {
                return ge::GRAPH_FAILED;
            }
            out.SetDim(i, shapeData[permData[i]]);
        }
    }
    *yShape = out;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ConfusionTransposeD).InferShape(InferShapeConfusionTransposeD);

} // namespace ops
