import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import '../edge_infer_platform_interface.dart';
import 'edge_infer_exception.dart';
import 'model_format.dart';
import 'model_source.dart';
import 'tensor.dart';
import 'tensor_spec.dart';

/// The [EdgeInferPlatform] that talks to the Kotlin and Swift code.
///
/// The `edge_infer` channel has these methods:
///
/// | Method             | Arguments                                | Result                   |
/// | ------------------ | ---------------------------------------- | ------------------------ |
/// | `supportedFormats` | none                                     | list of format names     |
/// | `loadModel`        | `format`, `threads` (or null), a source  | `id`, `inputs`, `outputs` |
/// | `predict`          | `id`, `inputs` (name to tensor)          | name to tensor           |
/// | `disposeModel`     | `id`                                     | null                     |
///
/// * A source is `asset` and `package` (or null), or `path`, or `bytes`.
/// * A tensor is a map of `type`, `shape` and `bytes`, in native byte order.
/// * A spec is a map of `name`, `type` and `shape`, with -1 for a dimension of
///   any size.
/// * Formats, types and error codes are the names of the [ModelFormat],
///   [TensorType] and [EdgeInferErrorCode] values.
class MethodChannelEdgeInfer extends EdgeInferPlatform {
  /// The channel to the native code.
  @visibleForTesting
  final methodChannel = const MethodChannel('edge_infer');

  @override
  Future<Set<ModelFormat>> supportedFormats() async {
    final names = await _invoke<List<Object?>>('supportedFormats');
    return {
      for (final name in names!) ModelFormat.values.byName(name as String),
    };
  }

  @override
  Future<PlatformModel> loadModel(ModelSource source, {int? threads}) async {
    final reply = await _invoke<Map<Object?, Object?>>('loadModel', {
      'format': source.format.name,
      'threads': threads,
      ...switch (source) {
        AssetModelSource(:final key, :final package) => {
          'asset': key,
          'package': package,
        },
        FileModelSource(:final path) => {'path': path},
        BytesModelSource(:final bytes) => {'bytes': bytes},
      },
    });
    return PlatformModel(
      id: reply!['id'] as int,
      inputs: _decodeSpecs(reply['inputs']),
      outputs: _decodeSpecs(reply['outputs']),
    );
  }

  @override
  Future<Map<String, Tensor>> predict(
    int id,
    Map<String, Tensor> inputs,
  ) async {
    final reply = await _invoke<Map<Object?, Object?>>('predict', {
      'id': id,
      'inputs': {
        for (final MapEntry(key: name, value: tensor) in inputs.entries)
          name: {
            'type': tensor.type.name,
            'shape': tensor.shape,
            'bytes': tensor.bytes,
          },
      },
    });
    return {
      for (final MapEntry(key: name, value: tensor) in reply!.entries)
        name as String: _decodeTensor(tensor as Map<Object?, Object?>),
    };
  }

  @override
  Future<void> disposeModel(int id) => _invoke('disposeModel', {'id': id});

  Future<T?> _invoke<T>(String method, [Object? arguments]) async {
    try {
      return await methodChannel.invokeMethod<T>(method, arguments);
    } on PlatformException catch (e, stack) {
      Error.throwWithStackTrace(
        EdgeInferException(
          EdgeInferErrorCode.values.asNameMap()[e.code] ??
              EdgeInferErrorCode.unknown,
          e.message ?? e.code,
          details: e.details,
        ),
        stack,
      );
    } on MissingPluginException catch (_, stack) {
      Error.throwWithStackTrace(
        EdgeInferException(
          EdgeInferErrorCode.unsupportedPlatform,
          'edge_infer has no native implementation of $method() here.',
        ),
        stack,
      );
    }
  }
}

Tensor _decodeTensor(Map<Object?, Object?> map) => Tensor.fromBytes(
  TensorType.values.byName(map['type']! as String),
  map['bytes']! as Uint8List,
  shape: (map['shape']! as List<Object?>).cast<int>(),
);

List<TensorSpec> _decodeSpecs(Object? specs) => [
  for (final spec in (specs! as List<Object?>).cast<Map<Object?, Object?>>())
    TensorSpec(
      name: spec['name']! as String,
      type: TensorType.values.byName(spec['type']! as String),
      shape: [
        for (final dimension in (spec['shape']! as List<Object?>).cast<int>())
          dimension < 0 ? null : dimension,
      ],
    ),
];
