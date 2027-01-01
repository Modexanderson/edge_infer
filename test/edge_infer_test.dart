import 'package:flutter_test/flutter_test.dart';
import 'package:edge_infer/edge_infer.dart';
import 'package:edge_infer/edge_infer_platform_interface.dart';
import 'package:edge_infer/edge_infer_method_channel.dart';
import 'package:plugin_platform_interface/plugin_platform_interface.dart';

class MockEdgeInferPlatform
    with MockPlatformInterfaceMixin
    implements EdgeInferPlatform {
  @override
  Future<String?> getPlatformVersion() => Future.value('42');
}

void main() {
  final EdgeInferPlatform initialPlatform = EdgeInferPlatform.instance;

  test('$MethodChannelEdgeInfer is the default instance', () {
    expect(initialPlatform, isInstanceOf<MethodChannelEdgeInfer>());
  });

  test('getPlatformVersion', () async {
    EdgeInfer edgeInferPlugin = EdgeInfer();
    MockEdgeInferPlatform fakePlatform = MockEdgeInferPlatform();
    EdgeInferPlatform.instance = fakePlatform;

    expect(await edgeInferPlugin.getPlatformVersion(), '42');
  });
}
