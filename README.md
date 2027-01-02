# edge_infer

On-device ML inference for Flutter behind one API.

[![CI](https://github.com/modexanderson/edge_infer/actions/workflows/ci.yml/badge.svg)](https://github.com/modexanderson/edge_infer/actions)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)

> **Status: early development.** TensorFlow Lite models run on Android. Other
> formats, and iOS, are not connected yet: loading a model there fails with an
> `unsupportedFormat` error. Nothing is published to pub.dev.

## API

```dart
import 'package:edge_infer/edge_infer.dart';

final model = await EdgeModel.load(
  ModelSource.asset('assets/classifier.tflite'),
  threads: 4,
);

print(model.inputs);  // names, types and shapes the model expects
print(model.outputs);

final scores = await model.predict(
  Tensor.float32(pixels, shape: [1, 224, 224, 3]),
);
print(scores.values);

await model.dispose();
```

Models with several inputs or outputs use names:

```dart
final results = await model.predictAll({
  'input_ids': Tensor.int64(ids, shape: [1, ids.length]),
  'attention_mask': Tensor.int64(mask, shape: [1, mask.length]),
});
```

- **Sources:** `ModelSource.asset`, `ModelSource.file` and `ModelSource.bytes`.
  The format comes from the file extension unless you pass `format`.
- **Tensors:** a flat typed list plus a shape. Integers that do not fit the
  type throw instead of wrapping.
- **Errors:** inputs are checked against the model before native code runs, and
  the `ArgumentError` lists every problem. Native failures throw an
  `EdgeInferException` with a `code`.
- **Dispose:** waits for running predictions, then frees native memory.

`EdgeModel.supportedFormats()` tells you what the current platform can run.

Models load and run on background threads, one thread per model, so they do not
block the UI. Quantized models take and return their raw integer values.

## Runtimes

| Model format | Android | iOS     |
| ------------ | ------- | ------- |
| `.tflite`    | LiteRT 1.4 | planned |
| `.onnx`      | planned | not planned for 1.0 |
| Core ML      | n/a     | planned |

## Requirements

- Flutter 3.38.7 or later
- Android API 24 or later
- iOS 13.0 or later

## Development

```sh
flutter pub get
flutter analyze
flutter test

# Kotlin unit tests (build the example app once first)
cd example && flutter build apk --debug
cd android && ./gradlew :edge_infer:testDebugUnitTest
```

The integration tests run real models, so they need a device or emulator:

```sh
cd example && flutter test integration_test
```

`example/integration_test/make_models.py` builds those models and prints the
results TensorFlow gives for them.

The iOS tests need macOS. CI runs them on a simulator for every push.

## License

MIT
