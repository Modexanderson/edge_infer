import 'dart:io';

import 'package:edge_infer/edge_infer.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

// `make_models.py` builds these models and prints the expected results.
const _models = 'integration_test/models';

Matcher _throwsCode(EdgeInferErrorCode code) =>
    throwsA(isA<EdgeInferException>().having((e) => e.code, 'code', code));

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  Future<EdgeModel> load(String name, {int? threads}) async {
    final model = await EdgeModel.load(
      ModelSource.asset('$_models/$name.tflite'),
      threads: threads,
    );
    addTearDown(model.dispose);
    return model;
  }

  testWidgets('supports TensorFlow Lite', (_) async {
    expect(await EdgeModel.supportedFormats(), contains(ModelFormat.tflite));
  });

  testWidgets('runs a model with one input and output', (_) async {
    final model = await load('linear', threads: 2);
    expect('${model.inputs}', '[TensorSpec("x", float32, [1, 3])]');
    expect('${model.outputs}', '[TensorSpec("y", float32, [1, 2])]');

    final output = await model.predict(
      Tensor.float32([1, 2, 3], shape: [1, 3]),
    );
    expect(output.shape, [1, 2]);
    expect(output.values, [6.25, 11.5]);
  });

  testWidgets('loads from a file and from bytes', (_) async {
    final data = await rootBundle.load('$_models/linear.tflite');
    final bytes = Uint8List.sublistView(data);
    final folder = await Directory.systemTemp.createTemp();
    addTearDown(() => folder.delete(recursive: true));
    final file = File('${folder.path}/linear.tflite');
    await file.writeAsBytes(bytes);

    for (final source in [
      ModelSource.file(file.path),
      ModelSource.bytes(bytes, format: ModelFormat.tflite),
    ]) {
      final model = await EdgeModel.load(source);
      final output = await model.predict(
        Tensor.float32([1, 2, 3], shape: [1, 3]),
      );
      expect(output.values, [6.25, 11.5], reason: '$source');
      await model.dispose();
    }
  });

  testWidgets('handles several tensors, types and batch sizes', (_) async {
    final model = await load('mixed');
    expect({for (final s in model.inputs) s.name}, {'ids', 'scale'});
    expect({for (final s in model.outputs) s.name}, {'scaled', 'total'});
    expect(model.inputs.firstWhere((s) => s.name == 'ids').shape, [null, 2]);

    final three = await model.predictAll({
      'ids': Tensor.int32([1, 2, 3, 4, 5, 6], shape: [3, 2]),
      'scale': Tensor.float32([0.5], shape: []),
    });
    expect(three['scaled']!.shape, [3, 2]);
    expect(three['scaled']!.values, [0.5, 1, 1.5, 2, 2.5, 3]);
    expect(three['total']!.type, TensorType.int32);
    expect(three['total']!.values, [3, 7, 11]);

    final one = await model.predictAll({
      'ids': Tensor.int32([10, 20], shape: [1, 2]),
      'scale': Tensor.float32([2], shape: []),
    });
    expect(one['scaled']!.shape, [1, 2]);
    expect(one['scaled']!.values, [20, 40]);
    expect(one['total']!.values, [30]);
  });

  testWidgets('follows an output whose size depends on the data', (_) async {
    final model = await load('positives');
    for (final (input, expected) in [
      ([1.0, -2.0, 3.0, 4.0], [1.0, 3.0, 4.0]),
      ([-1.0, -2.0, 7.0, -4.0], [7.0]),
      ([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]),
      ([-1.0, -2.0, -3.0, -4.0], <double>[]),
    ]) {
      final output = await model.predict(Tensor.float32(input));
      expect(output.shape, [expected.length], reason: '$input');
      expect(output.values, expected);
    }
  });

  testWidgets('runs overlapping predictions, then disposes', (_) async {
    final model = await load('linear');
    final results = [
      for (var i = 0; i < 20; i++)
        model.predict(Tensor.float32([i.toDouble(), 0, 0], shape: [1, 3])),
    ];
    final disposal = model.dispose();
    for (final (i, result) in results.indexed) {
      expect((await result).values, [i + 0.5, -i - 0.5]);
    }
    await disposal;
  });

  testWidgets('says why a model cannot be loaded', (_) async {
    final junk = Uint8List.fromList(List.filled(64, 7));
    await expectLater(
      EdgeModel.load(const ModelSource.asset('missing.tflite')),
      _throwsCode(EdgeInferErrorCode.modelNotFound),
    );
    await expectLater(
      EdgeModel.load(const ModelSource.file('/missing.tflite')),
      _throwsCode(EdgeInferErrorCode.modelNotFound),
    );
    await expectLater(
      EdgeModel.load(ModelSource.bytes(junk, format: ModelFormat.tflite)),
      _throwsCode(EdgeInferErrorCode.invalidModel),
    );
    await expectLater(
      EdgeModel.load(const ModelSource.asset('$_models/unsupported.tflite')),
      _throwsCode(EdgeInferErrorCode.unsupportedModel),
    );
    await expectLater(
      EdgeModel.load(ModelSource.bytes(junk, format: ModelFormat.coreml)),
      _throwsCode(EdgeInferErrorCode.unsupportedFormat),
    );
  });
}
