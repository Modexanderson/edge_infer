import 'package:edge_infer/edge_infer.dart';
import 'package:edge_infer/edge_infer_platform_interface.dart';
import 'package:edge_infer_example/main.dart';
import 'package:flutter_test/flutter_test.dart';

class _FakePlatform extends EdgeInferPlatform {
  _FakePlatform(this.formats);

  final Set<ModelFormat> formats;

  @override
  Future<Set<ModelFormat>> supportedFormats() async => formats;
}

void main() {
  testWidgets('lists the supported formats', (tester) async {
    EdgeInferPlatform.instance = _FakePlatform({
      ModelFormat.tflite,
      ModelFormat.onnx,
    });
    await tester.pumpWidget(const ExampleApp());
    await tester.pumpAndSettle();
    expect(find.text('Runs: tflite, onnx'), findsOneWidget);
  });

  testWidgets('says so when there are none', (tester) async {
    EdgeInferPlatform.instance = _FakePlatform({});
    await tester.pumpWidget(const ExampleApp());
    await tester.pumpAndSettle();
    expect(find.text('No model runtimes on this platform yet'), findsOneWidget);
  });
}
