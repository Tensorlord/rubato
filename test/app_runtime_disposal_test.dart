import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';
import 'package:rubato/app.dart';
import 'package:rubato/playback/requested_playback_runtime.dart';
import 'package:rubato/trackwatch/track_change_service.dart';
import 'package:rubato/ui/state/auth_controller.dart';

class _AuthController extends Mock implements AuthController {}

class _RequestedPlaybackRuntime extends Mock
    implements RequestedPlaybackRuntime {}

class _TrackChangeService extends Mock implements TrackChangeService {}

void main() {
  testWidgets('app root disposes the shared policy runtime and trackwatch', (
    tester,
  ) async {
    final auth = _AuthController();
    final runtime = _RequestedPlaybackRuntime();
    final trackWatch = _TrackChangeService();
    when(() => auth.status).thenReturn(AuthStatus.signedOut);
    when(() => auth.isSigningIn).thenReturn(false);
    when(() => runtime.dispose()).thenAnswer((_) async {});
    when(() => trackWatch.stop()).thenReturn(null);

    await tester.pumpWidget(
      RubatoApp(
        authController: auth,
        requestedPlaybackRuntime: runtime,
        trackChangeService: trackWatch,
      ),
    );
    await tester.pumpWidget(const SizedBox.shrink());

    verify(() => runtime.dispose()).called(1);
    verify(() => trackWatch.stop()).called(1);
  });
}
