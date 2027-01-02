package org.tensorflow.lite

/**
 * The shape [tensor] has after the latest run.
 *
 * LiteRT caches output shapes and only updates them when an input was resized. If the size of an
 * output depends on the data, as with object detection, `shape()` is then wrong from the second run
 * on. The method that updates the cache is package-private, which is why this file is in LiteRT's
 * package.
 */
internal fun freshShape(tensor: Tensor): IntArray {
    (tensor as TensorImpl).refreshShape()
    return tensor.shape()
}
