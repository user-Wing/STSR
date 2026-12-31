"""把固定 batch=1 的 OmniSR 五维 MatMul 改为 DirectML 可执行的等价四维计算。"""

import onnx
from onnx import helper


def lower_omni(path):
    model = onnx.load(str(path))
    if model.graph.input[0].type.tensor_type.shape.dim[0].dim_value != 1:
        raise ValueError("OmniSR requires a fixed batch of one")
    inferred = onnx.shape_inference.infer_shapes(model, data_prop=True).graph
    ranks = {x.name: len(x.type.tensor_type.shape.dim) for x in inferred.value_info}
    axis = "omnisr_batch_axis"
    model.graph.initializer.append(helper.make_tensor(axis, onnx.TensorProto.INT64, [1], [0]))
    nodes = []
    for i, node in enumerate(model.graph.node):
        if node.op_type != "MatMul" or any(ranks.get(name) != 5 for name in node.input):
            nodes.append(node)
            continue
        a, b = node.input
        left, right, out = (f"omnisr_mm_{i}_{v}" for v in ("lhs", "rhs", "result"))
        nodes.extend([
            helper.make_node("Squeeze", [a, axis], [left]),
            helper.make_node("Squeeze", [b, axis], [right]),
            helper.make_node("MatMul", [left, right], [out]),
            helper.make_node("Unsqueeze", [out, axis], node.output),
        ])
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
