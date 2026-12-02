"""Выполнение исходной модели без изменения её весов и структуры вычислений."""
from pathlib import Path
from threading import Lock

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
from onnx.reference.op_run import OpRun


class Reshape(OpRun):
    op_domain = ""
    op_schema = onnx.defs.get_schema("Reshape", 1, "")

    def _run(self, data, shape=None, consumed_inputs=None):
        target = [data.shape[i] if d == 0 else d for i, d in enumerate(shape)]
        return (data.reshape(target),)


def broadcast_rhs(a, b, axis, broadcast):
    if not broadcast:
        if a.shape != b.shape:
            raise ValueError("Legacy operator requires equal shapes")
        return b
    if b.size == 1:
        return b.reshape(())
    axis = a.ndim - b.ndim if axis is None else axis
    return b.reshape([1] * axis + list(b.shape) + [1] * (a.ndim - axis - b.ndim))


class Add(OpRun):
    op_domain = ""
    op_schema = onnx.defs.get_schema("Add", 1, "")

    def _run(self, a, b, axis=None, broadcast=0, consumed_inputs=None):
        return (a + broadcast_rhs(a, b, axis, broadcast),)


class Div(OpRun):
    op_domain = ""
    op_schema = onnx.defs.get_schema("Div", 1, "")

    def _run(self, a, b, axis=None, broadcast=0, consumed_inputs=None):
        return (a / broadcast_rhs(a, b, axis, broadcast),)


class Model:
    def __init__(self, path: Path):
        graph = onnx.load(path)
        if [(x.domain, x.version) for x in graph.opset_import] != [("", 1)]:
            raise ValueError("This adapter supports the supplied opset-1 MNIST model")
        self.inputs = [self.metadata(x) for x in graph.graph.input]
        self.outputs = [self.metadata(x) for x in graph.graph.output]
        self.runner = ReferenceEvaluator(graph, new_ops=[Reshape, Add, Div])
        self.lock = Lock()
        self.predict(np.zeros(self.inputs[0]["shape"], dtype=np.float32))

    @staticmethod
    def metadata(value):
        tensor = value.type.tensor_type
        if tensor.elem_type != onnx.TensorProto.FLOAT:
            raise ValueError("Only FP32 tensors supported")
        return {"name": value.name, "datatype": "FP32",
                "shape": [d.dim_value for d in tensor.shape.dim]}

    def predict(self, values):
        with self.lock, np.errstate(over="ignore", invalid="ignore"):
            result = self.runner.run(None, {self.inputs[0]["name"]: values})
        if any(not np.isfinite(x).all() for x in result):
            raise ValueError("Input caused non-finite model output")
        return result
