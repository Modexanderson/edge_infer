package com.artisanstudio.edge_infer

import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import org.mockito.Mockito.mock
import org.mockito.Mockito.verify
import org.mockito.Mockito.verifyNoMoreInteractions
import kotlin.test.Test
import kotlin.test.assertEquals

internal class EdgeInferPluginTest {
    private val result: MethodChannel.Result = mock(MethodChannel.Result::class.java)

    private fun call(
        method: String,
        arguments: Any? = null
    ) = EdgeInferPlugin().onMethodCall(MethodCall(method, arguments), result)

    @Test
    fun supportedFormats_listsTflite() {
        call("supportedFormats")

        verify(result).success(listOf("tflite"))
        verifyNoMoreInteractions(result)
    }

    @Test
    fun loadModel_rejectsOtherFormats() {
        call("loadModel", mapOf("format" to "coreml", "path" to "/m.mlmodel"))

        verify(result).error("unsupportedFormat", "No runtime for coreml models on Android.", null)
        verifyNoMoreInteractions(result)
    }

    @Test
    fun unknownMethod_isNotImplemented() {
        call("nope")

        verify(result).notImplemented()
        verifyNoMoreInteractions(result)
    }

    @Test
    fun uniqueNames_renamesOnlyRepeats() {
        assertEquals(listOf("a", "b"), uniqueNames(listOf("a", "b")))
        assertEquals(listOf("a", "a_3", "a_2", "a_4"), uniqueNames(listOf("a", "a", "a_2", "a")))
    }
}
