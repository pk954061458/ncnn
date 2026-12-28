# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import subprocess

import ncnn
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import helper


def test():
    shape = [1, 2, "H", "W"]
    nodes = []
    outputs = []
    for auto_pad in ("SAME_UPPER", "SAME_LOWER"):
        for kernel in ((2, 2), (2, 3), (3, 2), (3, 3), (1, 1)):
            for include_pad in ((None, 1) if kernel == (3, 3) else (0, 1)):
                name = "y%d" % len(nodes)
                attrs = dict(kernel_shape=kernel, auto_pad=auto_pad)
                if include_pad is not None:
                    attrs.update(strides=[1, 1], count_include_pad=include_pad, ceil_mode=0)
                nodes.append(helper.make_node("AveragePool", ["x"], [name], **attrs))
                outputs.append(helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape))

    model = helper.make_model(
        helper.make_graph(nodes, "same_avgpool2d", [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, shape)], outputs),
        opset_imports=[helper.make_opsetid("", 13)],
        ir_version=8,
    )
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, "test_onnx_avg_pool2d_same.onnx")

    subprocess.run(["../../src/pnnx", "test_onnx_avg_pool2d_same.onnx",
                    "inputshape=[1,2,2,2]", "inputshape2=[1,2,4,5]", "fp16=0"], check=True)

    import test_onnx_avg_pool2d_same_pnnx
    pnnx_model = test_onnx_avg_pool2d_same_pnnx.Model().eval()
    session = ort.InferenceSession("test_onnx_avg_pool2d_same.onnx", providers=["CPUExecutionProvider"])

    with ncnn.Net() as net:
        net.opt.num_threads = 1
        assert net.load_param("test_onnx_avg_pool2d_same.ncnn.param") == 0
        assert net.load_model("test_onnx_avg_pool2d_same.ncnn.bin") == 0

        for dims in ((1, 2, 2, 2), (1, 2, 4, 5)):
            x = torch.arange(1, np.prod(dims) + 1, dtype=torch.float32).reshape(dims) / 7
            a = session.run(None, {"x": x.numpy()})
            b = pnnx_model(x)
            assert len(a) == len(b) == len(nodes)

            with net.create_extractor() as ex:
                assert ex.input("in0", ncnn.Mat(x.numpy(), batch_index=0).clone()) == 0
                for i, (a0, b0) in enumerate(zip(a, b)):
                    ret, mat = ex.extract("out%d" % i)
                    assert ret == 0
                    c0 = mat.numpy(batch_index=0).copy()
                    if a0.shape != tuple(b0.shape) or a0.shape != c0.shape:
                        return False
                    if not np.allclose(a0, b0.detach().numpy(), rtol=1e-5, atol=1e-6) or not np.allclose(a0, c0, rtol=1e-5, atol=1e-6):
                        return False
    return True


if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
