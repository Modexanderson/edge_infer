import 'package:plugin_platform_interface/plugin_platform_interface.dart';

import 'edge_infer_method_channel.dart';

abstract class EdgeInferPlatform extends PlatformInterface {
  /// Constructs a EdgeInferPlatform.
  EdgeInferPlatform() : super(token: _token);

  static final Object _token = Object();

  static EdgeInferPlatform _instance = MethodChannelEdgeInfer();

  /// The default instance of [EdgeInferPlatform] to use.
  ///
  /// Defaults to [MethodChannelEdgeInfer].
  static EdgeInferPlatform get instance => _instance;

  /// Platform-specific implementations should set this with their own
  /// platform-specific class that extends [EdgeInferPlatform] when
  /// they register themselves.
  static set instance(EdgeInferPlatform instance) {
    PlatformInterface.verifyToken(instance, _token);
    _instance = instance;
  }

  Future<String?> getPlatformVersion() {
    throw UnimplementedError('platformVersion() has not been implemented.');
  }
}
