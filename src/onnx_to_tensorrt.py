    # TensorRT conversion helper (uses trtexec CLI if available)
    # Usage examples (CLI on Jetson / Linux):
    # 1) FP16 build (recommended on Jetson Xavier/Nano with TensorRT):
    #    trtexec --onnx=models/model.onnx --saveEngine=models/model_fp16.engine --fp16 --workspace=2048 --explicitBatch
    #
    # 2) INT8 build (requires calibration; advanced):
    #    trtexec --onnx=models/model.onnx --saveEngine=models/model_int8.engine --int8 --calib=<calib_file> --workspace=2048 --explicitBatch
    #
    # 3) Using TensorRT Python API (example scaffold; ensure tensorrt and pycuda are installed):
    #    python src/onnx_to_tensorrt.py --onnx models/model.onnx --engine models/model.engine --fp16
    #
    import argparse
    import os
    import sys

    def print_instructions():
        print("""TensorRT Conversion Instructions
    -----------------------------------
    Recommended (fastest, simplest): use trtexec (bundled with TensorRT).

    Example commands:

    # FP16 engine (recommended for Jetson Xavier/Nano):
    trtexec --onnx=models/model.onnx --saveEngine=models/model_fp16.engine --fp16 --workspace=2048 --explicitBatch

    # FP32 engine (baseline):
    trtexec --onnx=models/model.onnx --saveEngine=models/model_fp32.engine --workspace=2048 --explicitBatch

    # INT8 engine (requires calibration table or calibration stream):
    trtexec --onnx=models/model.onnx --saveEngine=models/model_int8.engine --int8 --workspace=2048 --explicitBatch --calib=<calib_file>

    # Basic performance test:
    trtexec --loadEngine=models/model_fp16.engine --batch=1 --iterations=100

    For Jetson devices, ensure you are on the L4T image that includes TensorRT and that trtexec is in PATH.
""")

    if __name__ == '__main__':
        print_instructions()
