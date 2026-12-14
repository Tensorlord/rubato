"""LC3 encode and decode at 16 kHz through the pinned liblc3 library, called in process with `ctypes`.

The library is Google's liblc3 v1.1.3 (Apache-2.0), built outside the repository with strict IEEE arithmetic.
A runtime configuration names its path (`lc3_library`). Only the file with
the pinned SHA-256 is loaded, because the bytes of a rendered row depend on the binary: an absent library is refused as
`channel_codec_unavailable`, any other file as `channel_codec_not_pinned`.

`use_library` binds the library for the process; `channel_rows.validate_channel_configuration` calls it with what the
configuration states, so a chain that uses LC3 is refused at configuration time when none is stated. Every file that can
be bound holds the same bytes, so which one is bound cannot change what a chain delivers. Each signal gets a fresh
encoder and decoder state and nothing is carried to the next one, so threads may code side by side.
"""
import ctypes
import hashlib

import numpy as np

from .custody import require, safe_path

SAMPLE_RATE_HZ = 16000
# The one library the renderer accepts. A rebuild with other flags or another version codes other bytes.
LIBRARY_SHA256 = "4f96ecceadad4b4577cf4f0136fa4a3b4aeecfb9cfeebe5b82cfec186c82c5d6"
FRAME_DURATIONS_MS = (7.5, 10)
# The frame sizes in bytes the codec takes outside its high-resolution mode (`lc3.h`).
MINIMUM_FRAME_BYTES = 20
MAXIMUM_FRAME_BYTES = 400
PCM_FORMAT_S16 = 0  # `enum lc3_pcm_format`
CONTIGUOUS_SAMPLES = 1  # the PCM stride of a mono signal

# The functions of the library's public C interface that are used: name, result type, argument types.
_SIGNATURES = (
    ("lc3_frame_samples", ctypes.c_int, (ctypes.c_int, ctypes.c_int)),
    ("lc3_delay_samples", ctypes.c_int, (ctypes.c_int, ctypes.c_int)),
    ("lc3_encoder_size", ctypes.c_uint, (ctypes.c_int, ctypes.c_int)),
    ("lc3_decoder_size", ctypes.c_uint, (ctypes.c_int, ctypes.c_int)),
    ("lc3_setup_encoder", ctypes.c_void_p, (ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p)),
    ("lc3_setup_decoder", ctypes.c_void_p, (ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p)),
    ("lc3_encode", ctypes.c_int, (ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                  ctypes.c_void_p)),
    ("lc3_decode", ctypes.c_int, (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                  ctypes.c_int)),
)

_library = None


def _load(path):
    try:
        content = path.read_bytes()
    except OSError as error:
        raise ValueError(f"channel_codec_unavailable: lc3_round_trip: cannot read {path}") from error
    require(hashlib.sha256(content).hexdigest() == LIBRARY_SHA256, f"channel_codec_not_pinned: lc3_round_trip: {path}")
    try:
        loaded = ctypes.CDLL(str(path))
    except OSError as error:
        raise ValueError(f"channel_codec_unavailable: lc3_round_trip: the library does not load: {path}") from error
    for name, result, arguments in _SIGNATURES:
        function = getattr(loaded, name)
        function.restype, function.argtypes = result, arguments
    return loaded


def use_library(path):
    """Bind the library at `path` for the process, or none when `path` is None; refuse an absent or another file."""
    global _library
    _library = None
    if path is not None:
        _library = _load(safe_path(str(path)))


def library():
    """The bound library; refused when there is none."""
    require(_library is not None,
            "channel_codec_unavailable: lc3_round_trip: no library is configured (`lc3_library`)")
    return _library


def _microseconds(frame_ms):
    return int(frame_ms * 1000)


def frame_bytes(frame_ms, bitrate_bps):
    """The bytes of one frame at the bit rate; None when they are not a whole number the codec takes.

    The codec would round a part of a byte down, and the coded rate would differ from the configured one.
    """
    count, remainder = divmod(bitrate_bps * _microseconds(frame_ms), 8 * 1_000_000)
    return count if not remainder and MINIMUM_FRAME_BYTES <= count <= MAXIMUM_FRAME_BYTES else None


def round_trip(pcm16, frame_ms, bitrate_bps):
    """Encode and decode one mono int16 16 kHz signal; return it aligned with the input and of the same length.

    The signal is padded with zeros to whole frames that also hold the codec delay, and the delay, which the library
    states for the frame duration, is cut from the front of the decoded signal.
    """
    codec = library()
    duration = _microseconds(frame_ms)
    samples = codec.lc3_frame_samples(duration, SAMPLE_RATE_HZ)
    delay = codec.lc3_delay_samples(duration, SAMPLE_RATE_HZ)
    size = frame_bytes(frame_ms, bitrate_bps)
    require(samples > 0 and delay >= 0 and size is not None, "lc3_frame_unsupported")
    frames = -(-(len(pcm16) + delay) // samples)
    padded = np.zeros(frames * samples, dtype="<i2")
    padded[:len(pcm16)] = pcm16
    decoded = np.zeros_like(padded)
    encoder_memory = ctypes.create_string_buffer(codec.lc3_encoder_size(duration, SAMPLE_RATE_HZ))
    decoder_memory = ctypes.create_string_buffer(codec.lc3_decoder_size(duration, SAMPLE_RATE_HZ))
    # The third argument 0: the PCM is at the sample rate of the coded stream.
    encoder = codec.lc3_setup_encoder(duration, SAMPLE_RATE_HZ, 0, encoder_memory)
    decoder = codec.lc3_setup_decoder(duration, SAMPLE_RATE_HZ, 0, decoder_memory)
    require(encoder and decoder, "lc3_setup_failed")
    packet = ctypes.create_string_buffer(size)
    source, target = padded.ctypes.data, decoded.ctypes.data
    for offset in range(0, padded.nbytes, samples * padded.itemsize):
        require(codec.lc3_encode(encoder, PCM_FORMAT_S16, source + offset, CONTIGUOUS_SAMPLES, size, packet) == 0,
                "lc3_encode_failed")
        # 0 is a decoded frame; 1 would be the codec's loss concealment, which no frame here asks for.
        require(codec.lc3_decode(decoder, packet, size, PCM_FORMAT_S16, target + offset, CONTIGUOUS_SAMPLES) == 0,
                "lc3_decode_failed")
    return decoded[delay:delay + len(pcm16)]
