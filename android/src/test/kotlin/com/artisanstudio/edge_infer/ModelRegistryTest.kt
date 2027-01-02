package com.artisanstudio.edge_infer

import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executor
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** Stands in for Android's main thread: [runNext] runs one posted task on the test's thread. */
private class FakeMainThread : Executor {
    private val tasks = LinkedBlockingQueue<Runnable>()

    override fun execute(task: Runnable) = tasks.put(task)

    fun runNext() = assertNotNull(tasks.poll(5, TimeUnit.SECONDS), "Nothing was posted").run()

    fun isIdle() = tasks.poll(200, TimeUnit.MILLISECONDS) == null
}

private class FakeModel(
    private val log: MutableList<String>,
    private val gate: CountDownLatch = CountDownLatch(0)
) : Model {
    override val inputs = emptyList<TensorSpec>()
    override val outputs = emptyList<TensorSpec>()
    val closed = CountDownLatch(1)
    var thread: Thread? = null

    override fun predict(inputs: Map<String, TensorData>): Map<String, TensorData> {
        gate.await(5, TimeUnit.SECONDS)
        thread = Thread.currentThread()
        log += "predict ${inputs.keys.single()}"
        if ("bad" in inputs) throw ModelException("inferenceFailed", "boom")
        return inputs
    }

    override fun close() {
        log += "close"
        closed.countDown()
    }
}

internal class ModelRegistryTest {
    private val main = FakeMainThread()
    private val registry = ModelRegistry(main)
    private val log = java.util.Collections.synchronizedList(mutableListOf<String>())
    private val tensor = TensorData("uint8", intArrayOf(1), byteArrayOf(1))

    private fun load(model: Model): Int {
        var id: Int? = null
        registry.load({ model }) { id = it.getOrThrow().first }
        main.runNext()
        return id!!
    }

    @Test
    fun predictsInOrderOffTheCallingThread_thenCloses() {
        val gate = CountDownLatch(1)
        val model = FakeModel(log, gate)
        val id = load(model)
        val replies = mutableListOf<String>()
        registry.predict(id, mapOf("a" to tensor)) { replies += it.getOrThrow().keys.single() }
        registry.predict(id, mapOf("b" to tensor)) { replies += it.getOrThrow().keys.single() }
        registry.dispose(id) { replies += "disposed" }
        gate.countDown()
        repeat(3) { main.runNext() }

        assertEquals(listOf("a", "b", "disposed"), replies)
        assertEquals(listOf("predict a", "predict b", "close"), log)
        assertNotEquals(Thread.currentThread(), model.thread)
    }

    @Test
    fun oneModelDoesNotBlockAnother() {
        val gate = CountDownLatch(1)
        val slow = load(FakeModel(log, gate))
        val fast = load(FakeModel(log))
        val replies = mutableListOf<String>()
        registry.predict(slow, mapOf("slow" to tensor)) { replies += "slow" }
        registry.predict(fast, mapOf("fast" to tensor)) { replies += "fast" }
        main.runNext()
        assertEquals(listOf("fast"), replies)
        gate.countDown()
        main.runNext()
        assertEquals(listOf("fast", "slow"), replies)
        registry.closeAll()
    }

    @Test
    fun reportsFailuresAndKeepsTheModelUsable() {
        var failure: Throwable? = null
        registry.load({ throw ModelException("invalidModel", "nope") }) { failure = it.exceptionOrNull() }
        main.runNext()
        assertEquals("invalidModel", (failure as ModelException).code)

        val id = load(FakeModel(log))
        registry.predict(id, mapOf("bad" to tensor)) { failure = it.exceptionOrNull() }
        main.runNext()
        assertEquals("inferenceFailed", (failure as ModelException).code)
        registry.predict(id, mapOf("good" to tensor)) { failure = it.exceptionOrNull() }
        main.runNext()
        assertNull(failure)
        registry.closeAll()
    }

    @Test
    fun rejectsAnUnknownId() {
        var failures = 0
        registry.predict(99, emptyMap()) { if (it.isFailure) failures++ }
        registry.dispose(99) { if (it.isFailure) failures++ }
        assertEquals(2, failures)
    }

    @Test
    fun closeAll_freesEveryModelAndDropsPendingReplies() {
        val gate = CountDownLatch(1)
        val busy = FakeModel(log, gate)
        val id = load(busy)
        registry.predict(id, mapOf("a" to tensor)) { error("Must not reply after closing") }

        val late = FakeModel(log)
        registry.load({
            gate.await(5, TimeUnit.SECONDS)
            late
        }) { error("Must not reply after closing") }

        registry.closeAll()
        gate.countDown()
        repeat(2) { main.runNext() }
        assertTrue(busy.closed.await(5, TimeUnit.SECONDS))
        assertTrue(late.closed.await(5, TimeUnit.SECONDS))
        assertTrue(main.isIdle())
    }
}
