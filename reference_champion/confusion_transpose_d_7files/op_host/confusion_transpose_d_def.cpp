/*!
 * \file confusion_transpose_d_def.cpp
 * \brief ConfusionTransposeD OpDef (Clean-Slate v8: zero .AutoContiguous() overhead)
 */
#include "register/op_def_registry.h"

namespace ops {
class ConfusionTransposeD : public OpDef {
public:
    explicit ConfusionTransposeD(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({
                ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16,
                ge::DT_INT8, ge::DT_INT16, ge::DT_INT32, ge::DT_INT64,
                ge::DT_UINT8, ge::DT_UINT16, ge::DT_UINT32, ge::DT_UINT64
            })
            .Format({
                ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND
            })
            .UnknownShapeFormat({
                ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND
            });
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({
                ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16,
                ge::DT_INT8, ge::DT_INT16, ge::DT_INT32, ge::DT_INT64,
                ge::DT_UINT8, ge::DT_UINT16, ge::DT_UINT32, ge::DT_UINT64
            })
            .Format({
                ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND
            })
            .UnknownShapeFormat({
                ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND
            });
        this->Attr("perm").ListInt();
        this->Attr("shape").ListInt();
        this->Attr("transpose_first").Bool();
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(ConfusionTransposeD);
} // namespace ops
