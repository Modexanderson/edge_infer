package com.artisanstudio.edge_infer

import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.Tensor
import org.tensorflow.lite.freshShape
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** A TensorFlow Lite model. */
internal class TfliteModel private constructor(
    private val interpreter: Interpreter
) : Model {
    private val inputTensors = List(interpreter.inputTensorCount, interpreter::getInputTensor)
    private val outputTensors = List(interpreter.outputTensorCount, interpreter::getOutputTensor)

    override val inputs: List<TensorSpec>
    override val outputs: List<TensorSpec>

    init {
        // Converters often rename tensors to things like "StatefulPartitionedCall:0", but keep the
        // original names in the model's signature.
        val signature = interpreter.signatureKeys.singleOrNull()
        inputs =
            describe(inputTensors, signature?.let(interpreter::getSignatureInputs)) {
                interpreter.getInputTensorFromSignature(it, signature)
            }
        outputs =
            describe(outputTensors, signature?.let(interpreter::getSignatureOutputs)) {
                interpreter.getOutputTensorFromSignature(it, signature)
            }
    }

    override fun predict(inputs: Map<String, TensorData>): Map<String, TensorData> {
        val buffers =
            this.inputs.mapIndexed { index, spec ->
                val input = inputs.getValue(spec.name)
                if (!input.shape.contentEquals(inputTensors[index].shape())) {
                    interpreter.resizeInput(index, input.shape)
                }
                ByteBuffer.wrap(input.bytes).order(ByteOrder.nativeOrder())
            }
        // No output buffers: their sizes may not be known until the model has run.
        interpreter.runForMultipleInputsOutputs(buffers.toTypedArray(), emptyMap<Int, Any>())
        return this.outputs.withIndex().associate { (index, spec) ->
            val tensor = outputTensors[index]
            val shape = freshShape(tensor)
            // LiteRT allocates nothing for an empty output, and throws if asked for its buffer.
            val bytes =
                if (0 in shape) {
                    ByteArray(0)
                } else {
                    val buffer = tensor.asReadOnlyBuffer()
                    ByteArray(buffer.remaining()).also(buffer::get)
                }
            spec.name to TensorData(spec.type, shape, bytes)
        }
    }

    override fun close() = interpreter.close()

    companion object {
        /** Loads [model], which must be a direct buffer in native byte order. */
        fun load(
            model: ByteBuffer,
            threads: Int?
        ): TfliteModel {
            val options = Interpreter.Options()
            threads?.let(options::setNumThreads)
            val interpreter =
                try {
                    Interpreter(model, options)
                } catch (e: IllegalArgumentException) {
                    // LiteRT reports both problems this way. Only failures after parsing the file
                    // are "internal" errors, such as an operator it does not have.
                    val code = if (e.message.orEmpty().startsWith("Internal error")) "unsupportedModel" else "invalidModel"
                    throw ModelException(code, e.message ?: "Not a valid TensorFlow Lite model.", e)
                } catch (e: IllegalStateException) {
                    throw ModelException("unsupportedModel", e.message ?: "LiteRT cannot run this model.", e)
                }
            return try {
                TfliteModel(interpreter)
            } catch (e: Throwable) {
                interpreter.close()
                throw when (e) {
                    is IllegalArgumentException, is IllegalStateException ->
                        ModelException("unsupportedModel", e.message ?: "LiteRT cannot run this model.", e)
                    else -> e
                }
            }
        }

        private fun describe(
            tensors: List<Tensor>,
            signatureNames: Array<String>?,
            lookUp: (String) -> Tensor
        ): List<TensorSpec> {
            val nameByIndex = signatureNames.orEmpty().associateBy { lookUp(it).index() }
            val names = uniqueNames(tensors.map { nameByIndex[it.index()] ?: it.name() })
            return tensors.zip(names) { tensor, name ->
                TensorSpec(name, typeName(tensor.dataType(), name), tensor.shapeSignature())
            }
        }

        private fun typeName(
            type: DataType,
            tensor: String
        ) = when (type) {
            DataType.FLOAT32 -> "float32"
            DataType.INT8 -> "int8"
            DataType.UINT8 -> "uint8"
            DataType.INT16 -> "int16"
            DataType.INT32 -> "int32"
            DataType.INT64 -> "int64"
            DataType.BOOL -> "boolean"
            else -> throw ModelException("unsupportedModel", "Tensor \"$tensor\" has type $type, which is not supported.")
        }
    }
}
