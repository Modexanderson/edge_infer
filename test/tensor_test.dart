import 'dart:typed_data';

import 'package:edge_infer/edge_infer.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('Tensor', () {
    test('defaults to one dimension', () {
      final tensor = Tensor.float32([1, 2, 3]);
      expect(tensor.type, TensorType.float32);
      expect(tensor.shape, [3]);
      expect(tensor.length, 3);
    });

    test('accepts a scalar and an empty tensor', () {
      expect(Tensor.int32([7], shape: []).length, 1);
      expect(Tensor.int32([], shape: [0, 4]).length, 0);
    });

    test('rejects a shape that does not match the values', () {
      expect(
        () => Tensor.float32([1, 2, 3], shape: [2, 2]),
        throwsArgumentError,
      );
      expect(
        () => Tensor.float32([1, 2], shape: [-1, -2]),
        throwsArgumentError,
      );
    });

    test('rejects integers that do not fit instead of wrapping them', () {
      expect(() => Tensor.uint8([0, 256]), throwsRangeError);
      expect(() => Tensor.uint8([-1]), throwsRangeError);
      expect(() => Tensor.int8([128]), throwsRangeError);
      expect(() => Tensor.int16([0x8000]), throwsRangeError);
      expect(() => Tensor.int32([0x80000000]), throwsRangeError);
      expect(Tensor.uint8([0, 255]).values, [0, 255]);
      expect(Tensor.int8([-128, 127]).values, [-128, 127]);
    });

    test('uses a matching typed list without copying it', () {
      final pixels = Float32List(4);
      final tensor = Tensor.float32(pixels);
      pixels[0] = 5;
      expect(tensor.values.first, 5);
    });

    test('has an unmodifiable shape', () {
      expect(() => Tensor.int32([1]).shape.add(1), throwsUnsupportedError);
    });

    test('reshapes without copying', () {
      final tensor = Tensor.int32([1, 2, 3, 4, 5, 6], shape: [2, 3]);
      final reshaped = tensor.reshape([3, 2]);
      expect(reshaped.shape, [3, 2]);
      expect(reshaped.values, same(tensor.values));
      expect(() => tensor.reshape([4]), throwsArgumentError);
    });

    final samples = {
      TensorType.float32: Tensor.float32([-1.5, 2.25]),
      TensorType.float64: Tensor.float64([-1.1, 1e300]),
      TensorType.int8: Tensor.int8([-128, 127]),
      TensorType.uint8: Tensor.uint8([0, 255]),
      TensorType.int16: Tensor.int16([-32768, 32767]),
      TensorType.int32: Tensor.int32([-2147483648, 2147483647]),
      TensorType.int64: Tensor.int64([-1 << 63, 1 << 62]),
      TensorType.boolean: Tensor.boolean([true, false]),
    };

    test('has a sample of every type', () {
      expect(samples.keys, unorderedEquals(TensorType.values));
    });

    for (final MapEntry(key: type, value: tensor) in samples.entries) {
      test('${type.name} survives a trip through unaligned bytes', () {
        expect(tensor.type, type);
        expect(tensor.bytes, hasLength(2 * type.bytesPerElement));

        final shifted = Uint8List(tensor.bytes.length + 1)
          ..setAll(1, tensor.bytes);
        final copy = Tensor.fromBytes(
          type,
          Uint8List.sublistView(shifted, 1),
          shape: [1, 2],
        );
        expect(copy.type, type);
        expect(copy.values, tensor.values);
        expect(copy.bytes, tensor.bytes);
      });
    }

    test('exposes only its own part of a larger buffer', () {
      final all = Float32List.fromList([1, 2, 3, 4]);
      final tensor = Tensor.float32(Float32List.sublistView(all, 1, 3));
      expect(tensor.bytes, hasLength(8));
      expect(
        Tensor.fromBytes(TensorType.float32, tensor.bytes, shape: [2]).values,
        [2, 3],
      );
    });

    test('rejects a byte count that is not a whole number of values', () {
      expect(
        () => Tensor.fromBytes(TensorType.float32, Uint8List(6), shape: [1]),
        throwsArgumentError,
      );
    });
  });

  group('TensorSpec', () {
    final spec = TensorSpec(
      name: 'image',
      type: TensorType.float32,
      shape: [null, 2],
    );

    test('accepts any size where the dimension is null', () {
      expect(spec.mismatch(Tensor.float32([1, 2], shape: [1, 2])), isNull);
      expect(
        spec.mismatch(Tensor.float32([1, 2, 3, 4], shape: [2, 2])),
        isNull,
      );
    });

    test('explains a wrong type, size or number of dimensions', () {
      expect(
        spec.mismatch(Tensor.uint8([1, 2], shape: [1, 2])),
        'expected float32, got uint8',
      );
      expect(
        spec.mismatch(Tensor.float32([1, 2, 3], shape: [1, 3])),
        'expected shape [?, 2], got [1, 3]',
      );
      expect(
        spec.mismatch(Tensor.float32([1, 2])),
        'expected shape [?, 2], got [2]',
      );
    });
  });
}
