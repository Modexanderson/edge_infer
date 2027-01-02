import 'dart:async';

import '../edge_infer_platform_interface.dart';
import 'edge_infer_exception.dart';
import 'model_format.dart';
import 'model_source.dart';
import 'tensor.dart';
import 'tensor_spec.dart';

/// A model loaded into a native runtime and ready to run.
///
/// Models hold native memory that Dart's garbage collector cannot see, so call
/// [dispose] when you are finished with one.
class EdgeModel {
  EdgeModel._(this._platform, this.format, PlatformModel model)
    : _id = model.id,
      inputs = List.unmodifiable(model.inputs),
      outputs = List.unmodifiable(model.outputs);

  /// Loads the model at [source].
  ///
  /// [threads] sets how many CPU threads the runtime may use. Leave it null for
  /// the runtime's default. Core ML manages threads itself and ignores it.
  ///
  /// Throws an [EdgeInferException] if the model cannot be loaded.
  static Future<EdgeModel> load(ModelSource source, {int? threads}) async {
    if (threads != null && threads < 1) {
      throw ArgumentError.value(threads, 'threads', 'Must be at least 1');
    }
    final platform = EdgeInferPlatform.instance;
    final format = source.format;
    final model = await platform.loadModel(source, threads: threads);
    return EdgeModel._(platform, format, model);
  }

  /// The model formats that can run on the current platform.
  static Future<Set<ModelFormat>> supportedFormats() =>
      EdgeInferPlatform.instance.supportedFormats();

  final EdgeInferPlatform _platform;
  final int _id;

  /// The format the model was loaded from.
  final ModelFormat format;

  /// The inputs the model expects, in the model's own order.
  final List<TensorSpec> inputs;

  /// The outputs the model produces, in the model's own order.
  final List<TensorSpec> outputs;

  int _running = 0;
  Completer<void>? _idle;
  Future<void>? _disposal;

  /// Whether [dispose] has been called.
  bool get isDisposed => _disposal != null;

  /// Runs a model that has one input and one output.
  ///
  /// Use [predictAll] for models with more. Throws a [StateError] if this model
  /// has more, or if it is disposed; an [ArgumentError] if [input] does not fit
  /// the model; and an [EdgeInferException] if the runtime fails.
  Future<Tensor> predict(Tensor input) async {
    if (inputs.length != 1 || outputs.length != 1) {
      throw StateError(
        'predict() needs a model with one input and one output, but this one '
        'has ${inputs.length} and ${outputs.length}. Use predictAll().',
      );
    }
    final results = await predictAll({inputs.single.name: input});
    return results[outputs.single.name]!;
  }

  /// Runs the model on tensors keyed by input name, and returns its outputs
  /// keyed by output name.
  ///
  /// The names are in [inputs] and [outputs]. Calls may overlap, but a model
  /// runs them one at a time.
  ///
  /// Throws a [StateError] if the model is disposed, an [ArgumentError] if
  /// [tensors] does not match [inputs], and an [EdgeInferException] if the
  /// runtime fails.
  Future<Map<String, Tensor>> predictAll(Map<String, Tensor> tensors) async {
    if (isDisposed) throw StateError('This model has been disposed.');
    _checkInputs(tensors);
    _running++;
    try {
      return await _platform.predict(_id, tensors);
    } finally {
      if (--_running == 0) _idle?.complete();
    }
  }

  /// Frees the model's native memory.
  ///
  /// Predictions already running finish first; new ones throw a [StateError].
  /// Calling this more than once is safe.
  Future<void> dispose() => _disposal ??= _dispose();

  Future<void> _dispose() async {
    if (_running > 0) await (_idle = Completer<void>()).future;
    await _platform.disposeModel(_id);
  }

  void _checkInputs(Map<String, Tensor> tensors) {
    final problems = <String>[];
    for (final spec in inputs) {
      final tensor = tensors[spec.name];
      final problem = tensor == null ? 'missing' : spec.mismatch(tensor);
      if (problem != null) problems.add('"${spec.name}": $problem');
    }
    final known = {for (final spec in inputs) spec.name};
    for (final name in tensors.keys) {
      if (!known.contains(name)) problems.add('"$name": not a model input');
    }
    if (problems.isNotEmpty) {
      throw ArgumentError(
        'Inputs do not fit the model. ${problems.join('; ')}',
      );
    }
  }
}
