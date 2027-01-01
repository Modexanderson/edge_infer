# edge_infer

On-device ML inference for Flutter behind one API.

[![CI](https://github.com/modexanderson/edge_infer/actions/workflows/ci.yml/badge.svg)](https://github.com/modexanderson/edge_infer/actions)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)

> **Status: early development.** The repo currently holds the plugin scaffold
> and CI. There is no inference API yet, and nothing is published to pub.dev.

## Goal

Load a model, run it, and get typed output back, with the same Dart code
whichever runtime executes the model.

| Model format | Android | iOS     |
| ------------ | ------- | ------- |
| `.tflite`    | planned | planned |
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

The iOS tests need macOS. CI runs them on a simulator for every push.

## License

MIT
