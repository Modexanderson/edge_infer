"""Builds the .tflite models in models/, which the integration tests run.

    python make_models.py

Needs TensorFlow. Prints each model's inputs and outputs, and the result that
TensorFlow's own interpreter gives for the inputs used in the tests.
"""

import os
import pathlib

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf


class Models(tf.Module):
    @tf.function(input_signature=[tf.TensorSpec([1, 3], tf.float32, "x")])
    def linear(self, x):
        """One input and output with fixed shapes."""
        weights = tf.constant([[1.0, -1.0], [2.0, 0.5], [0.25, 4.0]])
        return {"y": tf.matmul(x, weights) + tf.constant([0.5, -0.5])}

    @tf.function(
        input_signature=[
            tf.TensorSpec([None, 2], tf.int32, "ids"),
            tf.TensorSpec([], tf.float32, "scale"),
        ]
    )
    def mixed(self, ids, scale):
        """Two inputs and outputs of different types, with any batch size."""
        return {
            "scaled": tf.cast(ids, tf.float32) * scale,
            "total": tf.reduce_sum(ids, axis=1),
        }

    @tf.function(input_signature=[tf.TensorSpec([4], tf.float32, "x")])
    def positives(self, x):
        """An output whose size depends on the data, not on the input shape."""
        return {"kept": tf.boolean_mask(x, x > 0)}

    @tf.function(input_signature=[tf.TensorSpec([2, 2], tf.float32, "x")])
    def unsupported(self, x):
        """Uses a TensorFlow operator that the standard runtime does not have."""
        return {"y": tf.linalg.det(x)}


FEEDS = {
    "linear": [{"x": np.array([[1, 2, 3]], np.float32)}],
    "mixed": [
        {
            "ids": np.array([[1, 2], [3, 4], [5, 6]], np.int32),
            "scale": np.array(0.5, np.float32),
        }
    ],
    "positives": [
        {"x": np.array([1, -2, 3, 4], np.float32)},
        {"x": np.array([-1, -2, 7, -4], np.float32)},
    ],
}


def main():
    folder = pathlib.Path(__file__).parent / "models"
    models = Models()
    for name in ["linear", "mixed", "positives", "unsupported"]:
        function = getattr(models, name).get_concrete_function()
        converter = tf.lite.TFLiteConverter.from_concrete_functions([function], models)
        if name == "unsupported":
            converter.allow_custom_ops = True
        content = converter.convert()
        (folder / f"{name}.tflite").write_bytes(content)
        print(f"== {name}: {len(content)} bytes")
        if name not in FEEDS:
            try:
                tf.lite.Interpreter(model_content=content).allocate_tensors()
            except RuntimeError as error:
                print("  fails as intended:", str(error).splitlines()[0])
                continue
            raise AssertionError(f"{name} should not load")
        interpreter = tf.lite.Interpreter(model_content=content)
        print("  inputs ", [(d["name"], d["shape_signature"].tolist()) for d in interpreter.get_input_details()])
        print("  outputs", [(d["name"], d["shape_signature"].tolist()) for d in interpreter.get_output_details()])
        run = interpreter.get_signature_runner()
        for feed in FEEDS[name]:
            print("  ", {key: value.tolist() for key, value in run(**feed).items()})


if __name__ == "__main__":
    main()
