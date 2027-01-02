/// On-device ML inference for Flutter behind one API.
///
/// ```dart
/// import 'package:edge_infer/edge_infer.dart';
///
/// final model = await EdgeModel.load(
///   ModelSource.asset('assets/classifier.tflite'),
/// );
/// final scores = await model.predict(
///   Tensor.float32(pixels, shape: [1, 224, 224, 3]),
/// );
/// await model.dispose();
/// ```
library;

export 'src/edge_infer_exception.dart';
export 'src/edge_model.dart';
export 'src/model_format.dart';
export 'src/model_source.dart';
export 'src/tensor.dart';
export 'src/tensor_spec.dart';
