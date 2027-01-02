package com.artisanstudio.edge_infer

import android.content.res.AssetManager
import java.io.File
import java.io.FileInputStream
import java.io.FileNotFoundException
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

/**
 * Reads models into the direct buffers native runtimes need.
 *
 * Files are memory-mapped where possible, so a large model does not have to fit in the Java heap.
 */
internal object ModelFiles {
    fun fromBytes(bytes: ByteArray): ByteBuffer =
        ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).apply {
            put(bytes)
            rewind()
        }

    fun fromPath(path: String): ByteBuffer {
        val file = File(path)
        if (!file.isFile) throw notFound("No file at $path.")
        return try {
            FileInputStream(file).use { it.channel.map(FileChannel.MapMode.READ_ONLY, 0, file.length()) }
        } catch (e: IOException) {
            throw notFound("Cannot read $path: ${e.message}", e)
        }
    }

    /** Reads the asset at [path], a path inside the APK, which Dart code knows as [name]. */
    fun fromAsset(
        assets: AssetManager,
        path: String,
        name: String
    ): ByteBuffer {
        try {
            return assets.openFd(path).use { asset ->
                FileInputStream(asset.fileDescriptor).use {
                    it.channel.map(FileChannel.MapMode.READ_ONLY, asset.startOffset, asset.declaredLength)
                }
            }
        } catch (_: FileNotFoundException) {
            // Either it is missing, or it is compressed and cannot be mapped.
        }
        return try {
            fromBytes(assets.open(path).use { it.readBytes() })
        } catch (e: IOException) {
            throw notFound("No asset \"$name\". Is it listed in pubspec.yaml?", e)
        }
    }

    private fun notFound(
        message: String,
        cause: Throwable? = null
    ) = ModelException("modelNotFound", message, cause)
}
