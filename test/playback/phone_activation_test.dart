// Which listed device is "this phone": the one controllable Smartphone listed
// under any of the phone's own names (the model or the device name). Several
// matches or none is "not this phone"; the log line names no device.
import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';
import 'package:rubato/playback/phone_activation.dart';
import 'package:rubato/spotify/models.dart';
import 'package:rubato/spotify/spotify_api.dart';

class _MockApi extends Mock implements SpotifyApi {}

const String _model = 'model-x';
const String _deviceName = 'Owner phone 5G';
const List<String> _own = <String>[_model, _deviceName];

Device _device(
  String id,
  String name, {
  String type = 'Smartphone',
  bool restricted = false,
}) => Device(
  id: id,
  name: name,
  type: type,
  isActive: false,
  isRestricted: restricted,
);

void main() {
  group('phoneIn', () {
    test('the phone listed under its model', () {
      final listing = <Device>[
        _device('a', _model),
        _device('pc', 'Desk', type: 'Computer'),
      ];

      expect(PhoneActivation.phoneIn(listing, _own)?.id, 'a');
    });

    test('the phone listed under its device name', () {
      final listing = <Device>[_device('a', _deviceName)];

      expect(PhoneActivation.phoneIn(listing, _own)?.id, 'a');
    });

    test('one device matching under both names is one phone', () {
      // The model and the device name are equal on some phones; the list of
      // own names is distinct, but a device is matched once either way.
      expect(
        PhoneActivation.phoneIn(
          <Device>[_device('a', _model)],
          <String>[_model, _model],
        )?.id,
        'a',
      );
    });

    test('neither name: no phone', () {
      final listing = <Device>[_device('a', 'Somebody else phone')];

      expect(PhoneActivation.phoneIn(listing, _own), isNull);
    });

    test('two Smartphones under the two names are ambiguous: no phone', () {
      final listing = <Device>[_device('a', _model), _device('b', _deviceName)];

      expect(PhoneActivation.phoneIn(listing, _own), isNull);
    });

    test('two Smartphones under one name are ambiguous: no phone', () {
      final listing = <Device>[
        _device('a', _deviceName),
        _device('b', _deviceName),
      ];

      expect(PhoneActivation.phoneIn(listing, _own), isNull);
    });

    test('the name on another device type or a restricted one is no phone', () {
      expect(
        PhoneActivation.phoneIn(<Device>[
          _device('a', _deviceName, type: 'Computer'),
        ], _own),
        isNull,
      );
      expect(
        PhoneActivation.phoneIn(<Device>[
          _device('a', _deviceName, restricted: true),
        ], _own),
        isNull,
      );
    });

    test('no known names: no phone, and an empty name matches nothing', () {
      final listing = <Device>[_device('a', ''), _device('b', _model)];

      expect(PhoneActivation.phoneIn(listing, const <String>[]), isNull);
      expect(PhoneActivation.phoneIn(listing, const <String>['']), isNull);
    });
  });

  test(
    '"phone not listed" says which own name matched, by index, no names',
    () async {
      final logged = <String>[];
      final previous = debugPrint;
      debugPrint = (message, {wrapWidth}) => logged.add(message ?? '');
      addTearDown(() => debugPrint = previous);
      final api = _MockApi();
      // Two Smartphones under different own names: ambiguous, so not listed.
      final listing = <Device>[
        _device('a', _model),
        _device('b', _deviceName),
        _device('pc', 'Desk', type: 'Computer'),
      ];

      final result = await PhoneActivation(
        api: api,
        phoneNames: () async => _own,
        sleep: (_) async {},
      ).activate(listing);

      expect(result, isA<PhoneNotActivated>());
      verifyNever(() => api.transferPlayback(any()));
      final line = logged.singleWhere(
        (l) => l.startsWith('[transfer] phone not listed'),
      );
      expect(line, contains('3 device(s)'));
      expect(line, contains('ownName=0'));
      expect(line, contains('ownName=1'));
      expect(line, contains('ownName=none'));
      for (final secret in <String>[_model, _deviceName, 'Desk']) {
        expect(line, isNot(contains(secret)));
      }
    },
  );

  test('a match logs which own name matched, by index, no names', () async {
    final logged = <String>[];
    final previous = debugPrint;
    debugPrint = (message, {wrapWidth}) => logged.add(message ?? '');
    addTearDown(() => debugPrint = previous);
    final api = _MockApi();
    when(() => api.transferPlayback(any())).thenAnswer((_) async {});
    when(() => api.getPlayerState()).thenAnswer(
      (_) async => const PlayerSnapshot(
        device: Device(
          id: 'a',
          name: _deviceName,
          type: 'Smartphone',
          isActive: true,
        ),
        isPlaying: false,
        shuffleState: false,
        repeatState: RepeatMode.off,
      ),
    );

    final result = await PhoneActivation(
      api: api,
      phoneNames: () async => _own,
      sleep: (_) async {},
    ).activate(<Device>[_device('a', _deviceName)]);

    expect(result, isA<PhoneActivated>());
    final line = logged.singleWhere((l) => l.startsWith('[transfer] accepted'));
    expect(line, '[transfer] accepted, ownName=1');
    for (final secret in <String>[_model, _deviceName]) {
      expect(line, isNot(contains(secret)));
    }
  });
}
