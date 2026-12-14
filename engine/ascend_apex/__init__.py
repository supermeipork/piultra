"""Ascend Apex: Lean, deterministic Ascend 910B4 (CANN 9.1.0) operator optimization engine."""

__version__ = "1.0.0"

WHITELIST_7 = (
    "op_host/confusion_transpose_d_def.cpp",
    "op_host/confusion_transpose_d_infershape.cpp",
    "op_host/confusion_transpose_d_tiling.cpp",
    "op_kernel/confusion_transpose_d.cpp",
    "op_kernel/confusion_transpose_d.h",
    "op_kernel/confusion_transpose_d_tiling_data.h",
    "op_kernel/confusion_transpose_d_tiling_key.h",
)

DTYPE_BYTES = {
    "int8": 1, "uint8": 1, "bool": 1,
    "float16": 2, "bfloat16": 2, "int16": 2, "uint16": 2,
    "float32": 4, "int32": 4, "uint32": 4,
    "int64": 8, "uint64": 8, "float64": 8,
}
