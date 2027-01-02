import Flutter
import UIKit

/// Handles the `edge_infer` channel. `MethodChannelEdgeInfer` in Dart documents its methods.
public class EdgeInferPlugin: NSObject, FlutterPlugin {
  public static func register(with registrar: FlutterPluginRegistrar) {
    let channel = FlutterMethodChannel(name: "edge_infer", binaryMessenger: registrar.messenger())
    registrar.addMethodCallDelegate(EdgeInferPlugin(), channel: channel)
  }

  public func handle(_ call: FlutterMethodCall, result: @escaping FlutterResult) {
    switch call.method {
    case "supportedFormats":
      // No runtimes yet.
      result([String]())
    case "loadModel":
      let format = (call.arguments as? [String: Any])?["format"] as? String ?? "unknown"
      result(
        FlutterError(
          code: "unsupportedFormat",
          message: "No runtime for \(format) models on iOS.",
          details: nil))
    default:
      result(FlutterMethodNotImplemented)
    }
  }
}
