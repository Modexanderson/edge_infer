/// A model file format that `edge_infer` knows about.
///
/// Knowing a format does not mean the current device can run it. Use
/// `EdgeModel.supportedFormats` to find that out.
enum ModelFormat {
  /// TensorFlow Lite (`.tflite`).
  tflite(['.tflite']),

  /// ONNX (`.onnx`).
  onnx(['.onnx']),

  /// Core ML (`.mlmodel`, `.mlpackage` or compiled `.mlmodelc`).
  coreml(['.mlmodel', '.mlpackage', '.mlmodelc']);

  const ModelFormat(this.extensions);

  /// The file extensions this format uses, in lower case with the leading dot.
  final List<String> extensions;

  /// The format that [path]'s extension implies, or null if it is not one of
  /// the known [extensions].
  static ModelFormat? fromPath(String path) {
    var name = path.toLowerCase();
    // `.mlpackage` and `.mlmodelc` are directories, so allow a final slash.
    if (name.endsWith('/')) name = name.substring(0, name.length - 1);
    for (final format in values) {
      if (format.extensions.any(name.endsWith)) return format;
    }
    return null;
  }
}
