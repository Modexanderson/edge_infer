import 'dart:typed_data';

/// The element type of a [Tensor].
enum TensorType {
  /// 32-bit floating point.
  float32(4),

  /// 64-bit floating point.
  float64(8),

  /// 8-bit signed integer.
  int8(1),

  /// 8-bit unsigned integer.
  uint8(1),

  /// 16-bit signed integer.
  int16(2),

  /// 32-bit signed integer.
  int32(4),

  /// 64-bit signed integer.
  int64(8),

  /// True or false, stored as one byte holding 1 or 0.
  boolean(1);

  const TensorType(this.bytesPerElement);

  /// The size of one element in bytes.
  final int bytesPerElement;
}

/// A typed, multi-dimensional array: what goes into a model and what comes out.
///
/// Elements are stored flat in row-major order, so the last dimension varies
/// fastest. For a `[2, 3]` tensor, `values[4]` is row 1, column 1.
///
/// Each constructor takes an optional shape. Without one, the tensor has a
/// single dimension as long as its values; pass `shape: []` for a scalar.
///
/// Values already in the matching typed list (such as a [Float32List] for
/// [Tensor.float32]) are used directly, not copied. Do not change them while a
/// prediction is running.
final class Tensor {
  Tensor._(this.type, this.values, List<int>? shape)
    : shape = List.unmodifiable(shape ?? [values.length]) {
    final expected = _elementCount(this.shape);
    if (values.length != expected) {
      throw ArgumentError(
        'Shape ${this.shape} needs $expected values, but got ${values.length}.',
      );
    }
  }

  /// Creates a [TensorType.float32] tensor.
  factory Tensor.float32(List<double> values, {List<int>? shape}) => Tensor._(
    TensorType.float32,
    values is Float32List ? values : Float32List.fromList(values),
    shape,
  );

  /// Creates a [TensorType.float64] tensor.
  factory Tensor.float64(List<double> values, {List<int>? shape}) => Tensor._(
    TensorType.float64,
    values is Float64List ? values : Float64List.fromList(values),
    shape,
  );

  /// Creates a [TensorType.int8] tensor.
  ///
  /// Throws a [RangeError] if a value does not fit.
  factory Tensor.int8(List<int> values, {List<int>? shape}) => Tensor._(
    TensorType.int8,
    values is Int8List
        ? values
        : Int8List.fromList(_inRange(values, -0x80, 0x7f)),
    shape,
  );

  /// Creates a [TensorType.uint8] tensor.
  ///
  /// Throws a [RangeError] if a value does not fit.
  factory Tensor.uint8(List<int> values, {List<int>? shape}) => Tensor._(
    TensorType.uint8,
    values is Uint8List
        ? values
        : Uint8List.fromList(_inRange(values, 0, 0xff)),
    shape,
  );

  /// Creates a [TensorType.int16] tensor.
  ///
  /// Throws a [RangeError] if a value does not fit.
  factory Tensor.int16(List<int> values, {List<int>? shape}) => Tensor._(
    TensorType.int16,
    values is Int16List
        ? values
        : Int16List.fromList(_inRange(values, -0x8000, 0x7fff)),
    shape,
  );

  /// Creates a [TensorType.int32] tensor.
  ///
  /// Throws a [RangeError] if a value does not fit.
  factory Tensor.int32(List<int> values, {List<int>? shape}) => Tensor._(
    TensorType.int32,
    values is Int32List
        ? values
        : Int32List.fromList(_inRange(values, -0x80000000, 0x7fffffff)),
    shape,
  );

  /// Creates a [TensorType.int64] tensor.
  factory Tensor.int64(List<int> values, {List<int>? shape}) => Tensor._(
    TensorType.int64,
    values is Int64List ? values : Int64List.fromList(values),
    shape,
  );

  /// Creates a [TensorType.boolean] tensor.
  factory Tensor.boolean(List<bool> values, {List<int>? shape}) => Tensor._(
    TensorType.boolean,
    Uint8List.fromList([for (final value in values) value ? 1 : 0]),
    shape,
  );

  /// Creates a tensor from raw [bytes] in the device's byte order.
  ///
  /// Shares memory with [bytes] when their alignment allows it.
  factory Tensor.fromBytes(
    TensorType type,
    Uint8List bytes, {
    required List<int> shape,
  }) {
    final size = type.bytesPerElement;
    if (bytes.length % size != 0) {
      throw ArgumentError(
        '${bytes.length} bytes is not a whole number of ${type.name} values.',
      );
    }
    // A typed view must start at a multiple of its element size.
    final aligned = bytes.offsetInBytes % size == 0
        ? bytes
        : Uint8List.fromList(bytes);
    final buffer = aligned.buffer;
    final offset = aligned.offsetInBytes;
    final length = bytes.length ~/ size;
    return Tensor._(type, switch (type) {
      TensorType.float32 => buffer.asFloat32List(offset, length),
      TensorType.float64 => buffer.asFloat64List(offset, length),
      TensorType.int8 => buffer.asInt8List(offset, length),
      TensorType.uint8 || TensorType.boolean => aligned,
      TensorType.int16 => buffer.asInt16List(offset, length),
      TensorType.int32 => buffer.asInt32List(offset, length),
      TensorType.int64 => buffer.asInt64List(offset, length),
    }, shape);
  }

  /// The type of each element.
  final TensorType type;

  /// The size of each dimension. Empty for a scalar.
  final List<int> shape;

  /// The elements, flattened in row-major order.
  ///
  /// This is the typed list for [type], such as a [Float32List] for
  /// [TensorType.float32]. Booleans are 1 or 0 in a [Uint8List].
  final List<num> values;

  /// The number of elements.
  int get length => values.length;

  /// The elements as raw bytes in the device's byte order, sharing memory with
  /// [values].
  Uint8List get bytes => Uint8List.sublistView(values as TypedData);

  /// The same elements seen with a different [shape], sharing memory.
  ///
  /// Throws an [ArgumentError] if [shape] needs a different number of elements.
  Tensor reshape(List<int> shape) => Tensor._(type, values, shape);

  @override
  String toString() => 'Tensor(${type.name}, $shape)';
}

int _elementCount(List<int> shape) {
  var count = 1;
  for (final dimension in shape) {
    if (dimension < 0) {
      throw ArgumentError.value(shape, 'shape', 'Dimensions must not be < 0');
    }
    count *= dimension;
  }
  return count;
}

// Typed lists silently wrap values that do not fit, so check first.
List<int> _inRange(List<int> values, int min, int max) {
  for (var i = 0; i < values.length; i++) {
    RangeError.checkValueInInterval(values[i], min, max, 'values[$i]');
  }
  return values;
}
