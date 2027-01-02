import 'dart:typed_data';

import 'package:edge_infer/edge_infer.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('infers the format from the extension', () {
    const expected = {
      'assets/a.tflite': ModelFormat.tflite,
      '/data/B.ONNX': ModelFormat.onnx,
      'c.mlmodel': ModelFormat.coreml,
      'c.mlmodelc/': ModelFormat.coreml,
      'c.mlpackage': ModelFormat.coreml,
    };
    expected.forEach((path, format) {
      expect(ModelSource.asset(path).format, format, reason: path);
      expect(ModelSource.file(path).format, format, reason: path);
    });
  });

  test('needs an explicit format for an unknown extension', () {
    expect(
      () => const ModelSource.file('model.bin').format,
      throwsArgumentError,
    );
    expect(
      const ModelSource.file('model.bin', format: ModelFormat.onnx).format,
      ModelFormat.onnx,
    );
  });

  test('describes itself without dumping model bytes', () {
    expect(
      const ModelSource.asset('a.onnx', package: 'models').toString(),
      'asset "a.onnx" from package models',
    );
    expect(
      ModelSource.bytes(Uint8List(9), format: ModelFormat.onnx).toString(),
      '9 bytes in memory',
    );
  });
}
