import 'package:edge_infer/edge_infer.dart';
import 'package:flutter/material.dart';

void main() => runApp(const ExampleApp());

class ExampleApp extends StatefulWidget {
  const ExampleApp({super.key});

  @override
  State<ExampleApp> createState() => _ExampleAppState();
}

class _ExampleAppState extends State<ExampleApp> {
  late final Future<Set<ModelFormat>> _formats = EdgeModel.supportedFormats();

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'edge_infer example',
      home: Scaffold(
        appBar: AppBar(title: const Text('edge_infer')),
        body: Center(
          child: FutureBuilder(
            future: _formats,
            builder: (context, snapshot) {
              if (snapshot.hasError) return Text('${snapshot.error}');
              final formats = snapshot.data;
              if (formats == null) return const CircularProgressIndicator();
              return Text(
                formats.isEmpty
                    ? 'No model runtimes on this platform yet'
                    : 'Runs: ${formats.map((f) => f.name).join(', ')}',
              );
            },
          ),
        ),
      ),
    );
  }
}
