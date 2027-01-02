/// Why an `edge_infer` operation failed.
enum EdgeInferErrorCode {
  /// The asset or file does not exist or cannot be read.
  modelNotFound,

  /// The file exists, but the runtime could not parse it as a model.
  invalidModel,

  /// The current platform has no runtime for this model format.
  unsupportedFormat,

  /// The plugin has no implementation for the current platform.
  unsupportedPlatform,

  /// The model uses a tensor type or operator that the runtime cannot handle.
  unsupportedModel,

  /// The runtime failed while running the model.
  inferenceFailed,

  /// Any other failure. See [EdgeInferException.message].
  unknown,
}

/// A failure reported by the native side of the plugin.
///
/// Mistakes that can be caught before calling native code, such as passing a
/// tensor of the wrong shape, throw an [ArgumentError] or [StateError] instead.
class EdgeInferException implements Exception {
  /// Creates an exception.
  const EdgeInferException(this.code, this.message, {this.details});

  /// What kind of failure this is.
  final EdgeInferErrorCode code;

  /// A human-readable explanation.
  final String message;

  /// Extra information from the native runtime, if it gave any.
  final Object? details;

  @override
  String toString() => 'EdgeInferException(${code.name}): $message';
}
