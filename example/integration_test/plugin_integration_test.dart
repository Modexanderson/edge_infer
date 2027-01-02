import 'package:edge_infer/edge_infer.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  testWidgets('native side reports its formats', (tester) async {
    expect(await EdgeModel.supportedFormats(), isEmpty);
  });

  testWidgets('native errors arrive as EdgeInferException', (tester) async {
    await expectLater(
      EdgeModel.load(const ModelSource.file('/missing.tflite')),
      throwsA(
        isA<EdgeInferException>().having(
          (e) => e.code,
          'code',
          EdgeInferErrorCode.unsupportedFormat,
        ),
      ),
    );
  });
}
