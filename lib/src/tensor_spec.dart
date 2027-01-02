import 'tensor.dart';

/// What a model expects for one input, or produces for one output.
final class TensorSpec {
  /// Creates a spec.
  TensorSpec({
    required this.name,
    required this.type,
    required List<int?> shape,
  }) : shape = List.unmodifiable(shape);

  /// The tensor's name in the model. Unique among the model's inputs, and
  /// among its outputs.
  final String name;

  /// The type of each element.
  final TensorType type;

  /// The size of each dimension. A null dimension accepts any size.
  final List<int?> shape;

  /// Explains why [tensor] does not fit this spec, or returns null if it does.
  String? mismatch(Tensor tensor) {
    if (tensor.type != type) {
      return 'expected ${type.name}, got ${tensor.type.name}';
    }
    var fits = tensor.shape.length == shape.length;
    for (var i = 0; fits && i < shape.length; i++) {
      fits = shape[i] == null || shape[i] == tensor.shape[i];
    }
    return fits ? null : 'expected shape $_shapeText, got ${tensor.shape}';
  }

  String get _shapeText => '[${shape.map((d) => d ?? '?').join(', ')}]';

  @override
  String toString() => 'TensorSpec("$name", ${type.name}, $_shapeText)';
}
