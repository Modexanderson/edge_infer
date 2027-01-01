import 'edge_infer_platform_interface.dart';

class EdgeInfer {
  Future<String?> getPlatformVersion() {
    return EdgeInferPlatform.instance.getPlatformVersion();
  }
}
