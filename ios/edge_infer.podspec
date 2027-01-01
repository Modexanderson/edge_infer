#
# To learn more about a Podspec see http://guides.cocoapods.org/syntax/podspec.html.
# Run `pod lib lint edge_infer.podspec` to validate before publishing.
#
Pod::Spec.new do |s|
  s.name             = 'edge_infer'
  s.version          = '0.0.1'
  s.summary          = 'On-device ML inference for Flutter behind one API.'
  s.description      = <<-DESC
On-device ML inference for Flutter behind one API: TensorFlow Lite and ONNX on Android, TensorFlow Lite and Core ML on iOS.
                       DESC
  s.homepage         = 'https://github.com/modexanderson/edge_infer'
  s.license          = { :file => '../LICENSE' }
  s.author           = { 'Mordecai Shekwogaza' => 'mordecai.a.d@gmail.com' }
  s.source           = { :path => '.' }
  s.source_files = 'Classes/**/*'
  s.dependency 'Flutter'
  s.platform = :ios, '13.0'

  # Flutter.framework does not contain a i386 slice.
  s.pod_target_xcconfig = { 'DEFINES_MODULE' => 'YES', 'EXCLUDED_ARCHS[sdk=iphonesimulator*]' => 'i386' }
  s.swift_version = '5.0'

  # If your plugin requires a privacy manifest, for example if it uses any
  # required reason APIs, update the PrivacyInfo.xcprivacy file to describe your
  # plugin's privacy impact, and then uncomment this line. For more information,
  # see https://developer.apple.com/documentation/bundleresources/privacy_manifest_files
  # s.resource_bundles = {'edge_infer_privacy' => ['Resources/PrivacyInfo.xcprivacy']}
end
