import 'dart:async';

import 'package:edge_infer/edge_infer.dart';
import 'package:edge_infer/edge_infer_platform_interface.dart';
import 'package:flutter_test/flutter_test.dart';

/// Adds 1 to every input value. Each prediction waits for [gate] if it is set.
class _FakePlatform extends EdgeInferPlatform {
  _FakePlatform({required this.inputs, required this.outputs});

  final List<TensorSpec> inputs;
  final List<TensorSpec> outputs;
  final log = <String>[];
  Completer<void>? gate;
  Object? failure;

  @override
  Future<PlatformModel> loadModel(ModelSource source, {int? threads}) async {
    log.add('load $source threads=$threads');
    return PlatformModel(id: 42, inputs: inputs, outputs: outputs);
  }

  @override
  Future<Map<String, Tensor>> predict(
    int id,
    Map<String, Tensor> inputs,
  ) async {
    log.add('predict $id');
    await gate?.future;
    if (failure case final failure?) throw failure;
    final values = [for (final v in inputs.values.first.values) v + 1.0];
    return {for (final spec in outputs) spec.name: Tensor.float32(values)};
  }

  @override
  Future<void> disposeModel(int id) async => log.add('dispose $id');
}

TensorSpec _spec(String name) =>
    TensorSpec(name: name, type: TensorType.float32, shape: [2]);

void main() {
  late _FakePlatform platform;

  Future<EdgeModel> load({
    List<String> inputs = const ['in'],
    List<String> outputs = const ['out'],
  }) {
    EdgeInferPlatform.instance = platform = _FakePlatform(
      inputs: inputs.map(_spec).toList(),
      outputs: outputs.map(_spec).toList(),
    );
    return EdgeModel.load(const ModelSource.asset('m.tflite'), threads: 2);
  }

  Matcher argumentErrorSaying(String text) => throwsA(
    isA<ArgumentError>().having(
      (e) => '${e.message}',
      'message',
      contains(text),
    ),
  );

  test('loads, predicts and disposes', () async {
    final model = await load();
    expect(model.format, ModelFormat.tflite);
    expect(model.inputs.single.name, 'in');
    expect(model.outputs.single.name, 'out');

    final output = await model.predict(Tensor.float32([1, 2]));
    expect(output.values, [2, 3]);

    await model.dispose();
    expect(model.isDisposed, isTrue);
    expect(platform.log, [
      'load asset "m.tflite" threads=2',
      'predict 42',
      'dispose 42',
    ]);
  });

  test('rejects a bad thread count or unknown format before loading', () async {
    await load();
    platform.log.clear();
    await expectLater(
      EdgeModel.load(const ModelSource.asset('m.tflite'), threads: 0),
      throwsArgumentError,
    );
    await expectLater(
      EdgeModel.load(const ModelSource.asset('m.bin')),
      throwsArgumentError,
    );
    expect(platform.log, isEmpty);
  });

  test('predict() refuses models with several inputs or outputs', () async {
    final input = Tensor.float32([1, 2]);
    await expectLater(
      (await load(inputs: ['a', 'b'])).predict(input),
      throwsStateError,
    );
    await expectLater(
      (await load(outputs: ['a', 'b'])).predict(input),
      throwsStateError,
    );
  });

  test('predictAll() handles several inputs and outputs by name', () async {
    final model = await load(inputs: ['a', 'b'], outputs: ['x', 'y']);
    final results = await model.predictAll({
      'a': Tensor.float32([1, 2]),
      'b': Tensor.float32([3, 4]),
    });
    expect(results.keys, ['x', 'y']);
  });

  test('reports every input problem without calling native code', () async {
    final model = await load(inputs: ['a', 'b']);
    platform.log.clear();
    final prediction = model.predictAll({
      'a': Tensor.float32([1, 2, 3]),
      'c': Tensor.float32([1, 2]),
    });
    await expectLater(
      prediction,
      argumentErrorSaying(
        '"a": expected shape [2], got [3]; "b": missing; '
        '"c": not a model input',
      ),
    );
    expect(platform.log, isEmpty);
  });

  test('dispose() waits for every running prediction', () async {
    final model = await load();
    platform.log.clear();
    final gate = platform.gate = Completer<void>();
    final first = model.predict(Tensor.float32([1, 2]));
    final second = model.predict(Tensor.float32([3, 4]));
    final disposal = model.dispose();
    await pumpEventQueue();
    expect(platform.log, ['predict 42', 'predict 42']);

    await expectLater(model.predict(Tensor.float32([1, 2])), throwsStateError);
    gate.complete();
    expect((await first).values, [2, 3]);
    expect((await second).values, [4, 5]);
    await disposal;
    expect(platform.log, ['predict 42', 'predict 42', 'dispose 42']);
  });

  test('dispose() still frees the model when a prediction fails', () async {
    final model = await load();
    final gate = platform.gate = Completer<void>();
    platform.failure = const EdgeInferException(
      EdgeInferErrorCode.inferenceFailed,
      'boom',
    );
    final prediction = expectLater(
      model.predict(Tensor.float32([1, 2])),
      throwsA(isA<EdgeInferException>()),
    );
    final disposal = model.dispose();
    gate.complete();
    await prediction;
    await disposal;
    expect(platform.log.last, 'dispose 42');
  });

  test('dispose() frees the model only once', () async {
    final model = await load();
    await Future.wait([model.dispose(), model.dispose()]);
    await model.dispose();
    expect(platform.log.where((entry) => entry == 'dispose 42'), hasLength(1));
  });
}
