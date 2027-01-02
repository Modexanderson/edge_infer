import Flutter
import UIKit
import XCTest

@testable import edge_infer

class RunnerTests: XCTestCase {

  private func call(_ method: String, _ arguments: Any? = nil) -> Any? {
    var reply: Any?
    let replied = expectation(description: "result is called")
    EdgeInferPlugin().handle(FlutterMethodCall(methodName: method, arguments: arguments)) {
      reply = $0
      replied.fulfill()
    }
    waitForExpectations(timeout: 1)
    return reply
  }

  func testSupportedFormatsIsEmptyUntilARuntimeIsAdded() {
    XCTAssertEqual(call("supportedFormats") as? [String], [])
  }

  func testLoadModelReportsUnsupportedFormat() {
    let error = call("loadModel", ["format": "coreml", "path": "/m.mlmodel"]) as? FlutterError
    XCTAssertEqual(error?.code, "unsupportedFormat")
    XCTAssertEqual(error?.message, "No runtime for coreml models on iOS.")
  }

  func testUnknownMethodIsNotImplemented() {
    XCTAssertTrue(call("nope") as? NSObject === FlutterMethodNotImplemented)
  }

}
