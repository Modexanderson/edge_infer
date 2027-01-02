import 'dart:typed_data';

import 'model_format.dart';

/// Where to load a model from.
sealed class ModelSource {
  const ModelSource._();

  /// A Flutter asset declared in `pubspec.yaml`.
  ///
  /// Set [package] when the asset belongs to a dependency. Set [format] only
  /// when the extension of [key] does not identify it.
  const factory ModelSource.asset(
    String key, {
    String? package,
    ModelFormat? format,
  }) = AssetModelSource;

  /// A model at [path] on the device's file system.
  ///
  /// Set [format] only when the extension of [path] does not identify it.
  const factory ModelSource.file(String path, {ModelFormat? format}) =
      FileModelSource;

  /// A model already in memory.
  ///
  /// Prefer [ModelSource.asset] or [ModelSource.file] for large models: bytes
  /// have to be copied to the native side.
  const factory ModelSource.bytes(
    Uint8List bytes, {
    required ModelFormat format,
  }) = BytesModelSource;

  /// The model's format.
  ///
  /// Throws an [ArgumentError] if it was not given and the file extension does
  /// not identify it.
  ModelFormat get format;
}

/// A model stored as a Flutter asset. See [ModelSource.asset].
final class AssetModelSource extends ModelSource {
  /// Creates a source for the asset [key].
  const AssetModelSource(this.key, {this.package, ModelFormat? format})
    : _format = format,
      super._();

  /// The asset key, as written in `pubspec.yaml`.
  final String key;

  /// The package that declares the asset, or null for the app itself.
  final String? package;

  final ModelFormat? _format;

  @override
  ModelFormat get format => _format ?? _inferFormat(key);

  @override
  String toString() =>
      'asset "$key"${package == null ? '' : ' from package $package'}';
}

/// A model stored as a file. See [ModelSource.file].
final class FileModelSource extends ModelSource {
  /// Creates a source for the file at [path].
  const FileModelSource(this.path, {ModelFormat? format})
    : _format = format,
      super._();

  /// The path of the model on the device.
  final String path;

  final ModelFormat? _format;

  @override
  ModelFormat get format => _format ?? _inferFormat(path);

  @override
  String toString() => 'file "$path"';
}

/// A model held in memory. See [ModelSource.bytes].
final class BytesModelSource extends ModelSource {
  /// Creates a source for [bytes] in the given [format].
  const BytesModelSource(this.bytes, {required this.format}) : super._();

  /// The contents of the model file.
  final Uint8List bytes;

  @override
  final ModelFormat format;

  @override
  String toString() => '${bytes.length} bytes in memory';
}

ModelFormat _inferFormat(String path) =>
    ModelFormat.fromPath(path) ??
    (throw ArgumentError.value(
      path,
      'path',
      'Cannot tell the model format from this extension. Pass `format`',
    ));
