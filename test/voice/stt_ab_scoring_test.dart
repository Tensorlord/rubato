// Transcription-accuracy scoring of the STT bake-off. Expected values are
// worked out by hand from the word sequences, not read from the scorer.
import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/stt_ab_scoring.dart';

void main() {
  const references = <AbUtterance>[
    AbUtterance(id: 'u1', text: 'puść Metallica', langHint: 'mixed'), // 2 words
    AbUtterance(id: 'u2', text: 'następny utwór', langHint: 'pl'), // 2 words
    AbUtterance(id: 'u3', text: 'volume forty', langHint: 'en'), // 2 words
    AbUtterance(id: 'u4', text: 'pauza', langHint: 'pl'), // 1 word
  ];

  group('transcriptWords', () {
    test('ignores case and punctuation but keeps diacritics', () {
      expect(transcriptWords('Puść, METALLICA!'), <String>[
        'puść',
        'metallica',
      ]);
      expect(transcriptWords('puśc'), isNot(transcriptWords('puść')));
    });

    test('keeps digits and drops empty pieces', () {
      expect(transcriptWords('  volume 40 % '), <String>['volume', '40']);
    });
  });

  group('wordEditDistance', () {
    test('counts a substitution, an insertion and a deletion as one each', () {
      expect(wordEditDistance(['a', 'b', 'c'], ['a', 'x', 'c']), 1);
      expect(wordEditDistance(['a', 'b'], ['a', 'b', 'c']), 1);
      expect(wordEditDistance(['a', 'b', 'c'], ['a', 'c']), 1);
    });

    test('is the number of reference words against an empty hypothesis', () {
      expect(wordEditDistance(['a', 'b', 'c'], const <String>[]), 3);
    });
  });

  group('AbScorer', () {
    test('word error rate is edits over reference words of the corpus', () {
      final score = const AbScorer().score('groq', references, const [
        // one substitution (Metalika), exact otherwise
        AbTranscription(id: 'u1', text: 'puść Metalika', latencyMs: 400),
        AbTranscription(id: 'u2', text: 'Następny utwór.', latencyMs: 300),
        // one substitution (40 for forty is not a match)
        AbTranscription(id: 'u3', text: 'volume 40', latencyMs: 350),
        // one substitution and one insertion
        AbTranscription(id: 'u4', text: 'play something', latencyMs: 500),
      ]);
      expect(score.utterances, 4);
      expect(score.referenceWords, 7);
      expect(score.wordErrors, 4);
      expect(score.exactMatches, 1);
      expect(score.errors, 0);
      expect(score.wordErrorRate, closeTo(4 / 7, 1e-9));
    });

    test('an engine error and a missing id count every reference word', () {
      final score = const AbScorer().score('ctc', references, const [
        AbTranscription(id: 'u1', text: 'puść Metallica', latencyMs: 900),
        AbTranscription(
          id: 'u2',
          text: '',
          latencyMs: 0,
          error: 'decode failed',
        ),
        // u3, u4 missing entirely
      ]);
      expect(score.errors, 3);
      expect(score.exactMatches, 1);
      expect(score.wordErrors, 2 + 2 + 1); // u2, u3, u4 in full
      expect(score.latenciesMs, <int>[900]);
    });

    test(
      'failing is never better than a wrong transcript of the same length',
      () {
        const one = <AbUtterance>[
          AbUtterance(id: 'a', text: 'next track', langHint: 'en'),
        ];
        final wrong = const AbScorer().score('x', one, const [
          AbTranscription(id: 'a', text: 'lost cause', latencyMs: 1),
        ]);
        final failed = const AbScorer().score('x', one, const [
          AbTranscription(id: 'a', text: '', latencyMs: 1, error: 'timeout'),
        ]);
        expect(failed.wordErrorRate, greaterThanOrEqualTo(wrong.wordErrorRate));
      },
    );

    test('percentiles over sorted latencies', () {
      final score = const AbScorer().score(
        'x',
        const [AbUtterance(id: 'a', text: 'next', langHint: 'en')],
        const [AbTranscription(id: 'a', text: 'next', latencyMs: 250)],
      );
      expect(score.p50LatencyMs, 250);
      expect(score.p95LatencyMs, 250);
    });
  });

  group('name accuracy (names found after case, punctuation and diacritic '
      'folding)', () {
    int found(String transcript, List<String> names) {
      final score = const AbScorer().score(
        'x',
        [
          AbUtterance(
            id: 'a',
            text: 'irrelevant',
            langHint: 'mixed',
            names: names,
          ),
        ],
        [AbTranscription(id: 'a', text: transcript, latencyMs: 1)],
      );
      expect(score.referenceNames, names.length);
      return score.namesFound;
    }

    test('a name counts after case, punctuation and diacritic folding', () {
      expect(found('PLAY, quebonafide!', ['Quebonafide']), 1);
      expect(found('play sigur ros', ['Sigur Rós']), 1);
      expect(found('puść laki lan', ['Łąki Łan']), 1);
      expect(found('puść Sigur Rós', ['Sigur Ros']), 1);
      // Decomposed accent: "e" followed by U+0301.
      expect(found('play Beyoncé now', ['Beyoncé']), 1);
    });

    test('a partial name does not count', () {
      expect(found('play daft', ['Daft Punk']), 0);
      expect(found('play quebo nafide', ['Quebonafide']), 0);
      expect(found('play punk daft', ['Daft Punk']), 0);
    });

    test('a name inside a longer word does not count', () {
      expect(found('dodatkowy utwór', ['Doda']), 0);
    });

    test('every name of the utterance is counted on its own', () {
      expect(found('play daft punk by quebonafide', ['Daft Punk', 'Doda']), 1);
      expect(found('play daft punk and doda', ['Daft Punk', 'Doda']), 2);
    });

    test('an utterance without a transcript misses all its names', () {
      const references = [
        AbUtterance(
          id: 'a',
          text: 'play daft punk and doda',
          langHint: 'en',
          names: ['Daft Punk', 'Doda'],
        ),
        AbUtterance(
          id: 'b',
          text: 'play doda',
          langHint: 'en',
          names: ['Doda'],
        ),
        AbUtterance(id: 'c', text: 'pauza', langHint: 'pl'),
      ];
      final score = const AbScorer().score('x', references, const [
        AbTranscription(id: 'a', text: '', latencyMs: 9, error: 'timeout'),
        AbTranscription(id: 'b', text: 'play doda', latencyMs: 9),
        // c is missing entirely
      ]);
      expect(score.referenceNames, 3);
      expect(score.namesFound, 1);
      expect(score.nameAccuracy, closeTo(1 / 3, 1e-9));
    });

    test('the accuracy is undefined when the references hold no names', () {
      final score = const AbScorer().score(
        'x',
        const [AbUtterance(id: 'a', text: 'pauza', langHint: 'pl')],
        const [AbTranscription(id: 'a', text: 'pauza', latencyMs: 1)],
      );
      expect(score.nameAccuracy, isNull);
    });
  });

  group('language accuracy (reported language matches lang_hint)', () {
    bool matches(String? reported, String hint) {
      final score = const AbScorer().score(
        'x',
        [AbUtterance(id: 'a', text: 'pauza', langHint: hint)],
        [
          AbTranscription(
            id: 'a',
            text: 'pauza',
            latencyMs: 1,
            language: reported,
          ),
        ],
      );
      return score.languageMatches == 1;
    }

    test('pl accepts Polish only and en accepts English only', () {
      expect(matches('Polish', 'pl'), isTrue);
      expect(matches('English', 'pl'), isFalse);
      expect(matches('English', 'en'), isTrue);
      expect(matches('Polish', 'en'), isFalse);
    });

    test('mixed accepts pl and en and nothing else', () {
      expect(matches('Polish', 'mixed'), isTrue);
      expect(matches('English', 'mixed'), isTrue);
      expect(matches('German', 'mixed'), isFalse);
    });

    test('a code of the language table is read like its name', () {
      expect(matches('pl', 'pl'), isTrue);
      expect(matches('en', 'mixed'), isTrue);
    });

    test('no report, an unknown report or an error never matches', () {
      expect(matches(null, 'mixed'), isFalse);
      expect(matches('Klingon', 'mixed'), isFalse);
      final errored = const AbScorer().score(
        'x',
        const [AbUtterance(id: 'a', text: 'pauza', langHint: 'pl')],
        const [
          AbTranscription(
            id: 'a',
            text: '',
            latencyMs: 1,
            language: 'Polish',
            error: 'timeout',
          ),
        ],
      );
      expect(errored.languageMatches, 0);
    });

    test('a tag with a region, as Android reports it, matches its hint', () {
      expect(matches('pl-PL', 'pl'), isTrue);
      expect(matches('en-US', 'en'), isTrue);
      expect(matches('en-US', 'mixed'), isTrue);
      expect(matches('en-US', 'pl'), isFalse);
    });

    group('a candidate that reports no language', () {
      const references = [
        AbUtterance(id: 'p1', text: 'pauza', langHint: 'pl'),
        AbUtterance(id: 'e1', text: 'next', langHint: 'en'),
      ];
      const silent = [
        AbTranscription(id: 'p1', text: 'pauza', latencyMs: 1),
        AbTranscription(id: 'e1', text: 'next', latencyMs: 1),
      ];

      test('is not measurable on language, overall and by lang_hint', () {
        final all = const AbScorer().score('x', references, silent);
        expect(all.languageReported, isFalse);
        final byHint = const AbScorer().scoreByLangHint(
          'x',
          references,
          silent,
        );
        expect(byHint.values.every((s) => !s.languageReported), isTrue);
      });

      test('the report shows n/a in every table, and 0% for a reporter that '
          'never matched', () {
        final report = renderAbReport(references, {
          'quiet': silent,
          'wrong': const [
            AbTranscription(
              id: 'p1',
              text: 'pauza',
              latencyMs: 1,
              language: 'English',
            ),
            AbTranscription(
              id: 'e1',
              text: 'next',
              latencyMs: 1,
              language: 'Polish',
            ),
          ],
        });

        expect(report, contains('| quiet | 2 | - | n/a | 2 (100.0%) |'));
        expect(report, contains('| quiet | 1 | - | n/a | 1 (100.0%) |'));
        expect(report, contains('| wrong | 2 | - | 0/2 (0.0%) | 2 (100.0%) |'));
        expect(report, contains('`n/a` marks a candidate that reports no'));
      });

      test('reports on some utterances only still count the others as '
          'misses', () {
        final some = [
          const AbTranscription(
            id: 'p1',
            text: 'pauza',
            latencyMs: 1,
            language: 'pl-PL',
          ),
          silent[1],
        ];
        final all = const AbScorer().score('x', references, some);
        expect(all.languageReported, isTrue);
        expect(all.languageMatches, 1);
      });

      test(
        'an error row with a language does not make the engine reported',
        () {
          final all = const AbScorer().score('x', references, const [
            AbTranscription(
              id: 'p1',
              text: '',
              latencyMs: 1,
              language: 'Polish',
              error: 'boom',
            ),
            AbTranscription(id: 'e1', text: 'next', latencyMs: 1),
          ]);
          expect(all.languageReported, isFalse);
        },
      );
    });

    test('accuracy is matches over all utterances, also by lang_hint', () {
      const references = [
        AbUtterance(id: 'p1', text: 'pauza', langHint: 'pl'),
        AbUtterance(id: 'p2', text: 'stop', langHint: 'pl'),
        AbUtterance(id: 'e1', text: 'next', langHint: 'en'),
        AbUtterance(id: 'm1', text: 'play doda', langHint: 'mixed'),
      ];
      const transcriptions = [
        AbTranscription(
          id: 'p1',
          text: 'pauza',
          latencyMs: 1,
          language: 'Polish',
        ),
        AbTranscription(
          id: 'p2',
          text: 'stop',
          latencyMs: 1,
          language: 'English',
        ),
        AbTranscription(
          id: 'e1',
          text: 'next',
          latencyMs: 1,
          language: 'English',
        ),
        AbTranscription(
          id: 'm1',
          text: 'play doda',
          latencyMs: 1,
          language: 'Polish',
        ),
      ];
      final all = const AbScorer().score('x', references, transcriptions);
      expect(all.languageAccuracy, closeTo(3 / 4, 1e-9));
      final byHint = const AbScorer().scoreByLangHint(
        'x',
        references,
        transcriptions,
      );
      expect(byHint.keys, <String>['pl', 'en', 'mixed']);
      expect(byHint['pl']!.utterances, 2);
      expect(byHint['pl']!.languageAccuracy, 0.5);
      expect(byHint['en']!.languageAccuracy, 1);
      expect(byHint['mixed']!.languageAccuracy, 1);
    });
  });

  group('AbUtterance.fromJson', () {
    Map<String, dynamic> row([void Function(Map<String, dynamic>)? change]) {
      final json = <String, dynamic>{
        'id': 'u1',
        'text': 'puść Metallica',
        'lang_hint': 'mixed',
        'names': <String>['Metallica'],
      };
      change?.call(json);
      return json;
    }

    test('reads a valid row', () {
      final u = AbUtterance.fromJson(row());
      expect(u.id, 'u1');
      expect(u.langHint, 'mixed');
      expect(u.names, ['Metallica']);
    });

    final violations = <String, void Function(Map<String, dynamic>)>{
      'lang_hint outside pl, en, mixed': (j) => j['lang_hint'] = 'de',
      'missing lang_hint': (j) => j.remove('lang_hint'),
      'missing names': (j) => j.remove('names'),
      'a name without letters': (j) => j['names'] = <String>['!!!'],
      'a name that is not text': (j) => j['names'] = <Object>[1],
      'empty reference text': (j) => j['text'] = ' ',
      'empty id': (j) => j['id'] = '',
    };
    for (final entry in violations.entries) {
      test('rejects ${entry.key}', () {
        expect(
          () => AbUtterance.fromJson(row(entry.value)),
          throwsFormatException,
        );
      });
    }
  });

  group('AbTranscription JSON', () {
    test('a line round-trips with language, latency and error', () {
      const t = AbTranscription(
        id: 'u1',
        text: 'puść Metallica',
        latencyMs: 812,
        language: 'Polish',
      );
      final back = AbTranscription.fromJson(
        jsonDecode(t.toJsonLine()) as Map<String, dynamic>,
      );
      expect(back.id, 'u1');
      expect(back.text, 'puść Metallica');
      expect(back.latencyMs, 812);
      expect(back.language, 'Polish');
      expect(back.error, isNull);
    });
  });

  group('decideWinner (decision rule)', () {
    // 100 reference names and 100 reference words, so counts read as
    // percentages.
    AbEngineScore candidate(
      String name, {
      required int namesFound,
      required int wordErrors,
      required List<int> latencies,
    }) => AbEngineScore(
      engine: name,
      utterances: 10,
      exactMatches: 5,
      referenceWords: 100,
      wordErrors: wordErrors,
      errors: 0,
      latenciesMs: latencies,
      referenceNames: 100,
      namesFound: namesFound,
    );

    test('a candidate over the 1.5 s p95 budget cannot win', () {
      final decision = decideWinner([
        candidate('slow', namesFound: 90, wordErrors: 5, latencies: [1501]),
        candidate('fast', namesFound: 70, wordErrors: 20, latencies: [1500]),
      ]);
      expect(decision.winner, 'fast');
    });

    test('a candidate that never succeeded cannot win', () {
      final decision = decideWinner([
        candidate('broken', namesFound: 100, wordErrors: 0, latencies: []),
        candidate('works', namesFound: 10, wordErrors: 50, latencies: [900]),
      ]);
      expect(decision.winner, 'works');
    });

    test('no candidate within the budget gives no winner', () {
      final decision = decideWinner([
        candidate('a', namesFound: 90, wordErrors: 5, latencies: [2000]),
      ]);
      expect(decision.winner, isNull);
    });

    test('the highest name accuracy wins when the gap is 3 points or more', () {
      final decision = decideWinner([
        candidate('a', namesFound: 57, wordErrors: 1, latencies: [900]),
        candidate('b', namesFound: 60, wordErrors: 40, latencies: [900]),
      ]);
      expect(decision.winner, 'b');
    });

    test('a gap under 3 points is decided by the lower word error rate', () {
      final decision = decideWinner([
        candidate('a', namesFound: 58, wordErrors: 10, latencies: [900]),
        candidate('b', namesFound: 60, wordErrors: 12, latencies: [900]),
      ]);
      expect(decision.winner, 'a');
    });

    test('equal name accuracy and word error rate: the lower price wins', () {
      final scores = [
        candidate('a', namesFound: 60, wordErrors: 10, latencies: [900]),
        candidate('b', namesFound: 60, wordErrors: 10, latencies: [900]),
      ];
      expect(
        decideWinner(scores, pricePerAudioHour: {'a': 0.40, 'b': 0.22}).winner,
        'b',
      );
    });

    test('a tie that no step decides leaves the choice to the owner', () {
      final scores = [
        candidate('a', namesFound: 60, wordErrors: 10, latencies: [900]),
        candidate('b', namesFound: 60, wordErrors: 10, latencies: [900]),
      ];
      expect(decideWinner(scores).winner, isNull);
      expect(
        decideWinner(scores, pricePerAudioHour: {'a': 0.3, 'b': 0.3}).winner,
        isNull,
      );
    });
  });

  group('renderAbReport', () {
    const references = [
      AbUtterance(id: 'p1', text: 'puść Doda', langHint: 'pl', names: ['Doda']),
      AbUtterance(
        id: 'e1',
        text: 'play Metallica',
        langHint: 'en',
        names: ['Metallica'],
      ),
    ];

    test('prints the table, one table per lang_hint and the rule result', () {
      final report = renderAbReport(references, const {
        // names 2/2, language 2/2
        'good': [
          AbTranscription(
            id: 'p1',
            text: 'puść Doda',
            latencyMs: 300,
            language: 'Polish',
          ),
          AbTranscription(
            id: 'e1',
            text: 'play Metallica',
            latencyMs: 400,
            language: 'English',
          ),
        ],
        // names 1/2, language 1/2
        'worse': [
          AbTranscription(
            id: 'p1',
            text: 'puść Doda',
            latencyMs: 450,
            language: 'English',
          ),
          AbTranscription(
            id: 'e1',
            text: 'play Metalika',
            latencyMs: 350,
            language: 'English',
          ),
        ],
      });
      expect(report, contains('## All utterances'));
      expect(report, contains('## lang_hint: pl'));
      expect(report, contains('## lang_hint: en'));
      expect(report, isNot(contains('## lang_hint: mixed')));
      expect(report, contains('| good | 2 | 2/2 (100.0%) | 2/2 (100.0%) |'));
      expect(report, contains('| worse | 2 | 1/2 (50.0%) | 1/2 (50.0%) |'));
      expect(report, contains('## Decision rule'));
      expect(report, contains('**Result: good.**'));
    });
  });

  group('renderAbReportTable', () {
    test('emits the accuracy + latency markdown table', () {
      final table = renderAbReportTable(const [
        AbEngineScore(
          engine: 'groq',
          utterances: 60,
          exactMatches: 40,
          referenceWords: 200,
          wordErrors: 25,
          errors: 1,
          latenciesMs: [400, 500],
          referenceNames: 80,
          namesFound: 60,
          languageMatches: 54,
        ),
      ]);
      expect(table, contains('| Engine |'));
      expect(table, contains('Name accuracy'));
      expect(table, contains('Language accuracy'));
      expect(
        table,
        contains(
          '| groq | 60 | 60/80 (75.0%) | 54/60 (90.0%) | 40 (66.7%) | '
          '25/200 (12.5%) | 1 | 500 | 500 |',
        ),
      );
    });

    test('a corpus without names shows a dash, not 0%', () {
      final table = renderAbReportTable(const [
        AbEngineScore(
          engine: 'x',
          utterances: 1,
          exactMatches: 1,
          referenceWords: 2,
          wordErrors: 0,
          errors: 0,
          latenciesMs: [100],
        ),
      ]);
      expect(table, contains('| x | 1 | - | 0/1 (0.0%) |'));
    });
  });
}
