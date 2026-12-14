import 'dart:typed_data';

/// Pipeline sample rate: 16 kHz PCM16 mono — what sherpa-onnx KWS, Silero VAD,
/// sherpa-onnx CTC and the cloud uploads all consume.
const int pipelineSampleRate = 16000;

/// Encodes 16 kHz mono float PCM (-1..1) as a PCM16 WAV byte string — the
/// upload format of the cloud transcription endpoints.
Uint8List encodeWavPcm16(
  Float32List samples, {
  int sampleRate = pipelineSampleRate,
}) {
  const numChannels = 1;
  const bitsPerSample = 16;
  final byteRate = sampleRate * numChannels * bitsPerSample ~/ 8;
  final blockAlign = numChannels * bitsPerSample ~/ 8;
  final dataLength = samples.length * 2;

  final bytes = ByteData(44 + dataLength);
  void ascii(int offset, String s) {
    for (var i = 0; i < s.length; i++) {
      bytes.setUint8(offset + i, s.codeUnitAt(i));
    }
  }

  ascii(0, 'RIFF');
  bytes.setUint32(4, 36 + dataLength, Endian.little);
  ascii(8, 'WAVE');
  ascii(12, 'fmt ');
  bytes.setUint32(16, 16, Endian.little); // PCM fmt chunk size
  bytes.setUint16(20, 1, Endian.little); // PCM
  bytes.setUint16(22, numChannels, Endian.little);
  bytes.setUint32(24, sampleRate, Endian.little);
  bytes.setUint32(28, byteRate, Endian.little);
  bytes.setUint16(32, blockAlign, Endian.little);
  bytes.setUint16(34, bitsPerSample, Endian.little);
  ascii(36, 'data');
  bytes.setUint32(40, dataLength, Endian.little);
  for (var i = 0; i < samples.length; i++) {
    final clamped = samples[i].clamp(-1.0, 1.0);
    bytes.setInt16(44 + i * 2, (clamped * 32767).round(), Endian.little);
  }
  return bytes.buffer.asUint8List();
}

/// Encodes 16 kHz mono float PCM (-1..1) as raw little-endian PCM16 bytes with
/// no container: the `pcm_s16le_16` upload format of ElevenLabs.
Uint8List encodeRawPcm16(Float32List samples) {
  final bytes = ByteData(samples.length * 2);
  for (var i = 0; i < samples.length; i++) {
    final clamped = samples[i].clamp(-1.0, 1.0);
    bytes.setInt16(i * 2, (clamped * 32767).round(), Endian.little);
  }
  return bytes.buffer.asUint8List();
}
