package com.artisanstudio.edge_infer

import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import org.mockito.Mockito.mock
import org.mockito.Mockito.verify
import org.mockito.Mockito.verifyNoMoreInteractions
import kotlin.test.Test

internal class EdgeInferPluginTest {
    private val result: MethodChannel.Result = mock(MethodChannel.Result::class.java)

    private fun call(
        method: String,
        arguments: Any? = null
    ) = EdgeInferPlugin().onMethodCall(MethodCall(method, arguments), result)

    @Test
    fun supportedFormats_isEmptyUntilARuntimeIsAdded() {
        call("supportedFormats")

        verify(result).success(emptyList<String>())
        verifyNoMoreInteractions(result)
    }

    @Test
    fun loadModel_reportsUnsupportedFormat() {
        call("loadModel", mapOf("format" to "tflite", "path" to "/model.tflite"))

        verify(result).error("unsupportedFormat", "No runtime for tflite models on Android.", null)
        verifyNoMoreInteractions(result)
    }

    @Test
    fun unknownMethod_isNotImplemented() {
        call("nope")

        verify(result).notImplemented()
        verifyNoMoreInteractions(result)
    }
}
