package com.artisanstudio.edge_infer

import java.util.concurrent.Executor
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * Loads and runs models off the main thread.
 *
 * Each model has one thread of its own, so calls to the same model run in order while different
 * models can run at the same time. Call this class from the main thread only; [main] must run tasks
 * there, and every callback arrives there.
 */
internal class ModelRegistry(
    private val main: Executor
) {
    private class Entry(
        val model: Model,
        val worker: ExecutorService
    )

    private val entries = mutableMapOf<Int, Entry>()
    private var lastId = 0
    private var closed = false

    /** Runs [load] on a new thread and registers the model it returns. */
    fun load(
        load: () -> Model,
        callback: (Result<Pair<Int, Model>>) -> Unit
    ) {
        val worker = Executors.newSingleThreadExecutor { Thread(it, "edge_infer") }
        worker.execute {
            val result = runCatching(load)
            main.execute {
                val model = result.getOrNull()
                if (model == null) {
                    worker.shutdown()
                    callback(Result.failure(result.exceptionOrNull()!!))
                } else if (closed) {
                    // The Flutter engine went away while the model was loading.
                    close(Entry(model, worker))
                } else {
                    val id = ++lastId
                    entries[id] = Entry(model, worker)
                    callback(Result.success(id to model))
                }
            }
        }
    }

    fun predict(
        id: Int,
        inputs: Map<String, TensorData>,
        callback: (Result<Map<String, TensorData>>) -> Unit
    ) {
        val entry = entries[id] ?: return callback(Result.failure(noModel(id)))
        entry.worker.execute {
            val result = runCatching { entry.model.predict(inputs) }
            main.execute { if (!closed) callback(result) }
        }
    }

    /** Frees model [id] once its queued predictions have finished. */
    fun dispose(
        id: Int,
        callback: (Result<Unit>) -> Unit
    ) {
        val entry = entries.remove(id) ?: return callback(Result.failure(noModel(id)))
        close(entry) { result -> main.execute { if (!closed) callback(result) } }
    }

    /** Frees every model. Callbacks still pending are dropped. */
    fun closeAll() {
        closed = true
        entries.values.forEach { close(it) }
        entries.clear()
    }

    private fun close(
        entry: Entry,
        done: (Result<Unit>) -> Unit = {}
    ) {
        entry.worker.execute { done(runCatching { entry.model.close() }) }
        // Lets the tasks already queued finish, then ends the thread.
        entry.worker.shutdown()
    }

    private fun noModel(id: Int) = ModelException("unknown", "No model with id $id.")
}
