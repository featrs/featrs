"""Run an exported ONNX model for tests/onnx_parity.rs.

Usage: onnx_parity.py MODEL INPUTS

INPUTS is a JSON list of [name, NumPy dtype, values]. Prints the outputs as a
JSON list of [name, values]. Floats are integers that hold the bits of each
value, and every NaN is printed as the same one.
"""

import json
import sys

import numpy as np
import onnx
import onnxruntime

BITS = {"float32": np.uint32, "float64": np.uint64}


def to_array(dtype, values):
    if dtype in BITS:
        return np.array(values, dtype=BITS[dtype]).view(dtype)
    return np.array(values, dtype=object if dtype == "str" else dtype)


def to_list(array):
    bits = BITS.get(array.dtype.name)
    if bits is None:
        return array.tolist()
    return np.where(np.isnan(array), array.dtype.type(np.nan), array).view(bits).tolist()


def main():
    model, inputs = sys.argv[1:]
    onnx.checker.check_model(model, full_check=True)
    session = onnxruntime.InferenceSession(model, providers=["CPUExecutionProvider"])
    with open(inputs, encoding="utf-8") as file:
        feed = {name: to_array(dtype, values) for name, dtype, values in json.load(file)}
    assert [i.name for i in session.get_inputs()] == list(feed)
    names = [output.name for output in session.get_outputs()]
    arrays = session.run(None, feed)
    print(json.dumps([[name, to_list(array)] for name, array in zip(names, arrays)]))


if __name__ == "__main__":
    main()
