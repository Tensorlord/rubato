// App-link and Spotify-launch channel contracts.
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/app_links.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/core/spotify_launch_channel.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  const channel = MethodChannel('rubato/spotify_launch');

  tearDown(() {
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(channel, null);
  });

  test('openSpotifyApp returns unavailable without an installed app', () async {
    final launched = <Uri>[];
    final calls = <String>[];
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(channel, (call) async {
          calls.add(call.method);
          return false;
        });
    final links = AppLinks(launchExternalUrl: (uri) async => launched.add(uri));

    final opened = await links.openSpotifyApp();

    expect(opened, SpotifyLaunchOutcome.spotifyUnavailable);
    expect(calls, <String>['openSpotifyForRecovery']);
    expect(launched, isEmpty);
  });

  test('openSpotifyApp reports a successful user-tapped recovery', () async {
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(channel, (call) async => true);
    final links = AppLinks();

    expect(await links.openSpotifyApp(), SpotifyLaunchOutcome.opened);
  });

  test(
    'fresh start sends enable, foreground acknowledgement and the Spotify '
    'registration, and parses the outcome',
    () async {
      MethodCall? received;
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(channel, (call) async {
            received = call;
            return 'connected';
          });

      final outcome = await SpotifyLaunchChannel().finishFreshStart(
        visibleEnableCompleted: true,
        foregroundServiceStarted: true,
        clientId: 'client',
        redirectUri: 'app://callback',
      );

      expect(outcome, SpotifyConnectOutcome.connected);
      expect(received?.method, 'finishFreshStart');
      expect(received?.arguments, <String, Object>{
        'visibleEnableCompleted': true,
        'foregroundServiceStarted': true,
        'clientId': 'client',
        'redirectUri': 'app://callback',
      });
    },
  );

  test(
    'the approval step sends only the Spotify registration and parses the '
    'outcome; a platform failure is a failure outcome',
    () async {
      MethodCall? received;
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(channel, (call) async {
            received = call;
            return 'authorizationRequired';
          });

      final outcome = await SpotifyLaunchChannel().authorizeBackgroundConnection(
        clientId: 'client',
        redirectUri: 'app://callback',
      );

      expect(outcome, SpotifyConnectOutcome.authorizationRequired);
      expect(received?.method, 'authorizeSpotifyConnection');
      expect(received?.arguments, <String, Object>{
        'clientId': 'client',
        'redirectUri': 'app://callback',
      });

      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(channel, (call) async {
            throw PlatformException(code: 'boom');
          });
      expect(
        await SpotifyLaunchChannel().authorizeBackgroundConnection(
          clientId: 'client',
          redirectUri: 'app://callback',
        ),
        SpotifyConnectOutcome.failed,
      );
    },
  );

  test('every native outcome name parses; an unknown name is a failure', () {
    for (final outcome in SpotifyConnectOutcome.values) {
      expect(SpotifyConnectOutcome.fromWireName(outcome.name), outcome);
    }
    expect(
      SpotifyConnectOutcome.fromWireName('somethingNew'),
      SpotifyConnectOutcome.failed,
    );
    expect(
      SpotifyConnectOutcome.fromWireName(null),
      SpotifyConnectOutcome.failed,
    );
  });

  test('battery-whitelist guide opens dontkillmyapp.com', () async {
    final launched = <Uri>[];
    final links = AppLinks(launchExternalUrl: (uri) async => launched.add(uri));

    await links.openBatteryWhitelistGuide();

    expect(launched, <Uri>[Uri.parse(AppConfig.dontkillmyappUrl)]);
  });
}
