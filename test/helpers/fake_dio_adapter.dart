import 'dart:convert';
import 'dart:typed_data';

import 'package:dio/dio.dart';

/// Minimal `HttpClientAdapter` returning canned responses — tests the API
/// layer and interceptors without real sockets or timers beyond what the
/// code under test creates.
class FakeDioAdapter implements HttpClientAdapter {
  FakeDioAdapter(this.handler);

  /// Maps each request to its response. Throw inside to simulate network
  /// failures. Reassignable — tests swap it per case.
  Future<ResponseBody> Function(RequestOptions options) handler;

  int calls = 0;
  final List<RequestOptions> requests = <RequestOptions>[];

  @override
  Future<ResponseBody> fetch(
    RequestOptions options,
    Stream<Uint8List>? requestStream,
    Future<void>? cancelFuture,
  ) async {
    calls++;
    requests.add(options);
    return handler(options);
  }

  @override
  void close({bool force = false}) {}

  static ResponseBody json(
    int status,
    Map<String, dynamic> body, {
    Map<String, String>? headers,
  }) =>
      ResponseBody.fromString(
        const JsonEncoder().convert(body),
        status,
        headers: _wireHeaders(headers, json: true),
      );

  static ResponseBody empty(int status, {Map<String, String>? headers}) =>
      ResponseBody.fromString('', status, headers: _wireHeaders(headers));

  /// ResponseBody wants `Map<String, List<String>>`; the test API takes the
  /// friendlier single-value form and also pins the json content-type.
  static Map<String, List<String>> _wireHeaders(
    Map<String, String>? headers, {
    bool json = false,
  }) {
    final result = <String, List<String>>{
      for (final entry in (headers ?? const <String, String>{}).entries)
        entry.key: <String>[entry.value],
    };
    if (json) result['content-type'] = <String>['application/json'];
    return result;
  }
}
