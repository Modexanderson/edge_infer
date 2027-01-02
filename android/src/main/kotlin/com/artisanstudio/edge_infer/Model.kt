package com.artisanstudio.edge_infer

/** A tensor as it crosses the channel: [bytes] are in native order, [type] is a Dart `TensorType` name. */
internal class TensorData(
    val type: String,
    val shape: IntArray,
    val bytes: ByteArray
) {
    fun toMap(): Map<String, Any> = mapOf("type" to type, "shape" to shape, "bytes" to bytes)

    companion object {
        fun fromMap(map: Map<*, *>) =
            TensorData(
                map["type"] as String,
                (map["shape"] as List<*>).map { (it as Number).toInt() }.toIntArray(),
                map["bytes"] as ByteArray
            )
    }
}

/** Describes a model input or output. A dimension of -1 accepts any size. */
internal class TensorSpec(
    val name: String,
    val type: String,
    val shape: IntArray
) {
    fun toMap(): Map<String, Any> = mapOf("name" to name, "type" to type, "shape" to shape)
}

/** A model in a native runtime. Not thread-safe: [ModelRegistry] keeps each one on its own thread. */
internal interface Model : AutoCloseable {
    /** In model order, with unique names. */
    val inputs: List<TensorSpec>

    /** In model order, with unique names. */
    val outputs: List<TensorSpec>

    /** Runs the model. Dart has already checked that [inputs] has every name, type and shape right. */
    fun predict(inputs: Map<String, TensorData>): Map<String, TensorData>
}

/** A failure to report to Dart. [code] is a Dart `EdgeInferErrorCode` name. */
internal class ModelException(
    val code: String,
    message: String,
    cause: Throwable? = null
) : Exception(message, cause)

/** Makes [names] unique by adding `_2`, `_3` and so on to repeated ones. */
internal fun uniqueNames(names: List<String>): List<String> {
    val used = names.toMutableSet()
    val seen = mutableSetOf<String>()
    return names.map { name ->
        if (seen.add(name)) {
            name
        } else {
            generateSequence(2) { it + 1 }
                .map { "${name}_$it" }
                .first(used::add)
        }
    }
}
