package com.artisanstudio.edge_infer

import android.os.Handler
import android.os.Looper
import io.flutter.embedding.engine.plugins.FlutterPlugin
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import io.flutter.plugin.common.MethodChannel.MethodCallHandler
import java.nio.ByteBuffer

/** Handles the `edge_infer` channel. `MethodChannelEdgeInfer` in Dart documents its methods. */
class EdgeInferPlugin :
    FlutterPlugin,
    MethodCallHandler {
    private lateinit var binding: FlutterPlugin.FlutterPluginBinding
    private lateinit var channel: MethodChannel
    private lateinit var models: ModelRegistry

    override fun onAttachedToEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        this.binding = binding
        val handler = Handler(Looper.getMainLooper())
        models = ModelRegistry { handler.post(it) }
        channel = MethodChannel(binding.binaryMessenger, "edge_infer")
        channel.setMethodCallHandler(this)
    }

    override fun onDetachedFromEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        channel.setMethodCallHandler(null)
        models.closeAll()
    }

    override fun onMethodCall(
        call: MethodCall,
        result: MethodChannel.Result
    ) {
        when (call.method) {
            "supportedFormats" -> result.success(listOf("tflite"))
            "loadModel" -> loadModel(call, result)
            "predict" -> {
                val inputs =
                    call.argument<Map<String, Map<*, *>>>("inputs")!!.mapValues { TensorData.fromMap(it.value) }
                models.predict(call.argument<Int>("id")!!, inputs) { outputs ->
                    result.reply(outputs, "inferenceFailed") { it.mapValues { (_, tensor) -> tensor.toMap() } }
                }
            }
            "disposeModel" -> models.dispose(call.argument<Int>("id")!!) { result.reply(it, "unknown") { null } }
            else -> result.notImplemented()
        }
    }

    private fun loadModel(
        call: MethodCall,
        result: MethodChannel.Result
    ) {
        val format = call.argument<String>("format")
        if (format != "tflite") {
            result.error("unsupportedFormat", "No runtime for $format models on Android.", null)
            return
        }
        val threads = call.argument<Int>("threads")
        models.load({ TfliteModel.load(read(call), threads) }) { loaded ->
            result.reply(loaded, "unknown") { (id, model) ->
                mapOf(
                    "id" to id,
                    "inputs" to model.inputs.map { it.toMap() },
                    "outputs" to model.outputs.map { it.toMap() }
                )
            }
        }
    }

    private fun read(call: MethodCall): ByteBuffer {
        call.argument<ByteArray>("bytes")?.let { return ModelFiles.fromBytes(it) }
        call.argument<String>("path")?.let { return ModelFiles.fromPath(it) }
        val asset = call.argument<String>("asset")!!
        val names = binding.flutterAssets
        val path =
            call.argument<String>("package")?.let { names.getAssetFilePathByName(asset, it) }
                ?: names.getAssetFilePathByName(asset)
        return ModelFiles.fromAsset(binding.applicationContext.assets, path, asset)
    }

    /** Sends [outcome] to Dart. Failures without a code of their own get [defaultCode]. */
    private fun <T> MethodChannel.Result.reply(
        outcome: Result<T>,
        defaultCode: String,
        encode: (T) -> Any?
    ) = outcome.fold(
        { success(encode(it)) },
        { error((it as? ModelException)?.code ?: defaultCode, it.message ?: it.toString(), null) }
    )
}
