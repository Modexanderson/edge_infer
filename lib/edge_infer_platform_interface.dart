/// The interface between `EdgeModel` and the native code.
///
/// Apps do not need this. Import it to support another platform, or to replace
/// the native side with a fake in tests.
library;

import 'package:plugin_platform_interface/plugin_platform_interface.dart';

import 'src/edge_infer_exception.dart';
import 'src/method_channel_edge_infer.dart';
import 'src/model_format.dart';
import 'src/model_source.dart';
import 'src/tensor.dart';
import 'src/tensor_spec.dart';

/// A model that a platform implementation has loaded.
final class PlatformModel {
  /// Creates a description of a loaded model.
  const PlatformModel({
    required this.id,
    required this.inputs,
    required this.outputs,
  });

  /// Identifies the model in later calls.
  final int id;

  /// The model's inputs, in order, with unique names.
  final List<TensorSpec> inputs;

  /// The model's outputs, in order, with unique names.
  final List<TensorSpec> outputs;
}

/// What a platform has to implement to run models.
///
/// Implementations report failures as an [EdgeInferException].
abstract class EdgeInferPlatform extends PlatformInterface {
  /// Constructs the platform interface.
  EdgeInferPlatform() : super(token: _token);

  static final Object _token = Object();

  static EdgeInferPlatform _instance = MethodChannelEdgeInfer();

  /// The implementation in use. Defaults to [MethodChannelEdgeInfer].
  static EdgeInferPlatform get instance => _instance;

  static set instance(EdgeInferPlatform instance) {
    PlatformInterface.verifyToken(instance, _token);
    _instance = instance;
  }

  /// The formats this platform has a runtime for.
  Future<Set<ModelFormat>> supportedFormats() =>
      throw UnimplementedError('supportedFormats() is not implemented.');

  /// Loads the model at [source].
  Future<PlatformModel> loadModel(ModelSource source, {int? threads}) =>
      throw UnimplementedError('loadModel() is not implemented.');

  /// Runs model [id] on [inputs], keyed by name, and returns its outputs keyed
  /// by name.
  ///
  /// The caller has already checked [inputs] against the model. Calls for the
  /// same model may overlap; the implementation must run them one at a time.
  Future<Map<String, Tensor>> predict(int id, Map<String, Tensor> inputs) =>
      throw UnimplementedError('predict() is not implemented.');

  /// Frees model [id]. The caller does not use [id] again.
  Future<void> disposeModel(int id) =>
      throw UnimplementedError('disposeModel() is not implemented.');
}
