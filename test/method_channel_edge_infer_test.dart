import 'package:edge_infer/edge_infer.dart';
import 'package:edge_infer/edge_infer_platform_interface.dart';
import 'package:edge_infer/src/method_channel_edge_infer.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  final platform = MethodChannelEdgeInfer();
  final calls = <MethodCall>[];

  void reply(Object? Function(MethodCall call)? handler) {
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(
          platform.methodChannel,
          handler == null
              ? null
              : (call) async {
                  calls.add(call);
                  return handler(call);
                },
        );
  }

  setUp(calls.clear);
  tearDown(() => reply(null));

  Matcher throwsCode(EdgeInferErrorCode code) =>
      throwsA(isA<EdgeInferException>().having((e) => e.code, 'code', code));

  test('is the default platform', () {
    expect(EdgeInferPlatform.instance, isA<MethodChannelEdgeInfer>());
  });

  test('reads the supported formats', () async {
    reply((_) => ['tflite', 'onnx']);
    expect(await platform.supportedFormats(), {
      ModelFormat.tflite,
      ModelFormat.onnx,
    });
  });

  test('sends each kind of source and reads the specs', () async {
    reply(
      (_) => {
        'id': 7,
        'inputs': [
          {
            'name': 'image',
            'type': 'uint8',
            'shape': [-1, 224],
          },
        ],
        'outputs': [
          {'name': 'score', 'type': 'float32', 'shape': <int>[]},
        ],
      },
    );
    final model = await platform.loadModel(
      const ModelSource.asset('m.tflite', package: 'pkg'),
      threads: 3,
    );
    await platform.loadModel(const ModelSource.file('/m.onnx'));
    await platform.loadModel(
      ModelSource.bytes(Uint8List.fromList([1, 2]), format: ModelFormat.coreml),
    );

    expect(model.id, 7);
    expect(model.inputs.single.name, 'image');
    expect(model.inputs.single.type, TensorType.uint8);
    expect(model.inputs.single.shape, [null, 224]);
    expect(model.outputs.single.shape, isEmpty);
    expect(calls.map((call) => call.method).toSet(), {'loadModel'});
    expect(calls.map((call) => call.arguments), [
      {'format': 'tflite', 'threads': 3, 'asset': 'm.tflite', 'package': 'pkg'},
      {'format': 'onnx', 'threads': null, 'path': '/m.onnx'},
      {
        'format': 'coreml',
        'threads': null,
        'bytes': [1, 2],
      },
    ]);
  });

  test('sends and receives tensors', () async {
    reply((call) => (call.arguments as Map)['inputs']);
    final sent = {
      'a': Tensor.float32([1.5, -2], shape: [1, 2]),
      'b': Tensor.int64([1 << 40]),
    };
    final received = await platform.predict(7, sent);

    expect((calls.single.arguments as Map)['id'], 7);
    expect(received.keys, sent.keys);
    for (final name in sent.keys) {
      expect(received[name]!.type, sent[name]!.type);
      expect(received[name]!.shape, sent[name]!.shape);
      expect(received[name]!.values, sent[name]!.values);
    }
  });

  test('disposes by id', () async {
    reply((_) => null);
    await platform.disposeModel(7);
    expect(calls.single, isMethodCall('disposeModel', arguments: {'id': 7}));
  });

  test('turns native errors into EdgeInferException', () async {
    for (final code in EdgeInferErrorCode.values) {
      reply((_) => throw PlatformException(code: code.name, message: 'why'));
      await expectLater(platform.supportedFormats(), throwsCode(code));
    }
    reply((_) => throw PlatformException(code: 'something else'));
    await expectLater(
      platform.supportedFormats(),
      throwsCode(EdgeInferErrorCode.unknown),
    );
  });

  test('reports a platform without native code', () async {
    await expectLater(
      platform.supportedFormats(),
      throwsCode(EdgeInferErrorCode.unsupportedPlatform),
    );
  });
}
