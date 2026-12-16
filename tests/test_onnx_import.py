from __future__ import annotations

import numpy as np
import pytest

from deepcore import GraphValidationError, compile_graph
from deepcore.onnx_import import import_onnx

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from onnx import TensorProto, helper, numpy_helper  # noqa: E402


def _run_ort(model: onnx.ModelProto, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    output_names = [output.name for output in session.get_outputs()]
    results = session.run(output_names, inputs)
    return {name: np.asarray(value) for name, value in zip(output_names, results, strict=True)}


def test_import_onnx_mlp_with_gemm_matches_onnxruntime(tmp_path):
    rng = np.random.default_rng(11)
    w1 = rng.normal(0, 0.3, size=(6, 4)).astype(np.float32)
    b1 = rng.normal(0, 0.1, size=(6,)).astype(np.float32)
    w2 = rng.normal(0, 0.3, size=(6, 3)).astype(np.float32)
    b2 = rng.normal(0, 0.1, size=(3,)).astype(np.float32)

    graph_def = helper.make_graph(
        nodes=[
            helper.make_node(
                "Gemm", ["x", "w1", "b1"], ["/fc1/Gemm_out:0"], alpha=0.5, beta=2.0, transB=1
            ),
            helper.make_node("Relu", ["/fc1/Gemm_out:0"], ["relu_out"]),
            helper.make_node("Gemm", ["relu_out", "w2", "b2"], ["logits"]),
            helper.make_node("Tanh", ["logits"], ["output"]),
        ],
        name="mlp",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        outputs=[helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 3])],
        initializer=[
            numpy_helper.from_array(w1, name="w1"),
            numpy_helper.from_array(b1, name="b1"),
            numpy_helper.from_array(w2, name="w2"),
            numpy_helper.from_array(b2, name="b2"),
        ],
    )
    model = helper.make_model(graph_def, opset_imports=[helper.make_opsetid("", 17)])
    model_path = tmp_path / "mlp.onnx"
    onnx.save(model, model_path)

    deepcore_graph = import_onnx(model_path)
    inputs = {"x": rng.normal(size=(2, 4)).astype(np.float32)}
    expected = _run_ort(model, inputs)["output"]
    actual = compile_graph(deepcore_graph, optimize=True).run(inputs)["output"]
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_import_onnx_modern_block_matches_onnxruntime():
    rng = np.random.default_rng(29)
    proj = rng.normal(0, 0.3, size=(4, 4)).astype(np.float32)
    scale = rng.uniform(0.5, 1.5, size=(4,)).astype(np.float32)
    bias = rng.normal(0, 0.1, size=(4,)).astype(np.float32)
    shape_const = np.array([6, 4], dtype=np.int64)
    axes_const = np.array([0], dtype=np.int64)
    offset_const = np.array([4.0], dtype=np.float32)

    graph_def = helper.make_graph(
        nodes=[
            helper.make_node(
                "Constant", [], ["offset"], value=numpy_helper.from_array(offset_const)
            ),
            helper.make_node("Add", ["x", "offset"], ["shifted"]),
            helper.make_node("Sqrt", ["shifted"], ["rooted"]),
            helper.make_node("Sub", ["rooted", "offset"], ["subbed"]),
            helper.make_node("Div", ["subbed", "offset"], ["divved"]),
            helper.make_node(
                "LayerNormalization", ["divved", "scale", "bias"], ["normed"], axis=-1, epsilon=1e-5
            ),
            helper.make_node("Reshape", ["normed", "shape_const"], ["flat"]),
            helper.make_node("MatMul", ["flat", "proj"], ["mm"]),
            helper.make_node("Transpose", ["mm"], ["mm_t"], perm=[1, 0]),
            helper.make_node("Softmax", ["mm_t"], ["probs"], axis=0),
            helper.make_node("ReduceSum", ["probs", "axes_const"], ["reduced"], keepdims=0),
            helper.make_node("Identity", ["reduced"], ["final_out"]),
        ],
        name="modern_block",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3, 4])],
        outputs=[helper.make_tensor_value_info("final_out", TensorProto.FLOAT, [6])],
        initializer=[
            numpy_helper.from_array(proj, name="proj"),
            numpy_helper.from_array(scale, name="scale"),
            numpy_helper.from_array(bias, name="bias"),
            numpy_helper.from_array(shape_const, name="shape_const"),
            numpy_helper.from_array(axes_const, name="axes_const"),
        ],
    )
    model = helper.make_model(graph_def, opset_imports=[helper.make_opsetid("", 17)])
    deepcore_graph = import_onnx(model)

    inputs = {"x": rng.uniform(0.0, 2.0, size=(2, 3, 4)).astype(np.float32)}
    expected = _run_ort(model, inputs)["final_out"]
    actual = compile_graph(deepcore_graph, optimize=True).run(inputs)[deepcore_graph.outputs[0]]
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_import_onnx_rejects_dynamic_shapes_and_unsupported_ops():
    dynamic_graph = helper.make_graph(
        nodes=[helper.make_node("Relu", ["x"], ["y"])],
        name="dyn",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 4])],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 4])],
    )
    with pytest.raises(GraphValidationError, match="Dynamic dimension"):
        import_onnx(helper.make_model(dynamic_graph, opset_imports=[helper.make_opsetid("", 17)]))

    unsupported_graph = helper.make_graph(
        nodes=[helper.make_node("Sin", ["x"], ["y"])],
        name="unsup",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])],
    )
    with pytest.raises(NotImplementedError, match="Unsupported ONNX op"):
        import_onnx(
            helper.make_model(unsupported_graph, opset_imports=[helper.make_opsetid("", 17)])
        )

    no_outputs = helper.make_graph(
        nodes=[],
        name="empty",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        outputs=[],
    )
    with pytest.raises(GraphValidationError, match="no outputs"):
        import_onnx(helper.make_model(no_outputs, opset_imports=[helper.make_opsetid("", 17)]))

    int_input = helper.make_graph(
        nodes=[helper.make_node("Relu", ["x"], ["y"])],
        name="int_in",
        inputs=[helper.make_tensor_value_info("x", TensorProto.INT32, [2, 4])],
        outputs=[helper.make_tensor_value_info("y", TensorProto.INT32, [2, 4])],
    )
    with pytest.raises(NotImplementedError, match="Unsupported ONNX tensor element type"):
        import_onnx(helper.make_model(int_input, opset_imports=[helper.make_opsetid("", 17)]))

    bad_reshape = helper.make_graph(
        nodes=[helper.make_node("Reshape", ["x", "s"], ["y"])],
        name="bad_reshape",
        inputs=[
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4]),
            helper.make_tensor_value_info("s", TensorProto.FLOAT, [2]),
        ],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [4, 2])],
    )
    with pytest.raises(GraphValidationError, match="constant target shape"):
        import_onnx(helper.make_model(bad_reshape, opset_imports=[helper.make_opsetid("", 17)]))


def test_import_onnx_handles_opset11_reducesum_and_duplicate_sanitized_names():
    rng = np.random.default_rng(5)
    w = rng.normal(size=(3, 2)).astype(np.float64)
    graph_def = helper.make_graph(
        nodes=[
            helper.make_node("Gemm", ["0", "w"], ["/a/b:0"], transA=1),
            helper.make_node("Exp", ["/a/b:0"], ["/a/b_0"]),
            helper.make_node("Neg", ["/a/b_0"], ["/a/b:0_1"]),
            helper.make_node("ReduceSum", ["/a/b:0_1"], ["out"], keepdims=0),
        ],
        name="sanitized",
        inputs=[helper.make_tensor_value_info("0", TensorProto.DOUBLE, [3, 2])],
        outputs=[helper.make_tensor_value_info("out", TensorProto.DOUBLE, [])],
        initializer=[numpy_helper.from_array(w, name="w")],
    )
    model = helper.make_model(graph_def, opset_imports=[helper.make_opsetid("", 11)])
    deepcore_graph = import_onnx(model)
    inputs_ort = {"0": rng.normal(size=(3, 2)).astype(np.float64)}
    expected = _run_ort(model, inputs_ort)["out"]
    actual = compile_graph(deepcore_graph, optimize=True).run({"v_0": inputs_ort["0"]})["out"]
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
