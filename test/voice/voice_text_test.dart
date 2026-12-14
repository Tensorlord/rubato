import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/voice_text.dart';

void main() {
  group('normalizeVoiceText', () {
    test('ignores case and punctuation', () {
      expect(normalizeVoiceText('Play, Metallica!'), 'play metallica');
    });

    test('folds the Polish letters with diacritics', () {
      expect(normalizeVoiceText('Zażółć gęślą jaźń'), 'zazolc gesla jazn');
    });

    test('folds the Latin letters with diacritics of library names', () {
      expect(normalizeVoiceText('Beyoncé'), 'beyonce');
      expect(normalizeVoiceText('Sigur Rós'), 'sigur ros');
      expect(normalizeVoiceText('Motörhead'), 'motorhead');
      expect(normalizeVoiceText('Mötley Crüe'), 'motley crue');
      expect(normalizeVoiceText('Björk'), 'bjork');
      expect(normalizeVoiceText('Dvořák'), 'dvorak');
      expect(normalizeVoiceText('Gazeta Straße'), 'gazeta strasse');
    });

    test('keeps digits and collapses whitespace', () {
      expect(normalizeVoiceText('  Blink   182 \n'), 'blink 182');
    });

    test('an input of punctuation only is empty', () {
      expect(normalizeVoiceText('?!...'), '');
    });
  });
}
