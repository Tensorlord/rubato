"""Bluetooth CVSD (continuously variable slope delta modulation): the voice codec of a narrowband SCO link.

Source: Bluetooth Core Specification 5.4, Vol 2 Part B, section 9.2 (Equations 14 to 19, Figures 9.1 to 9.3,
Table 9.2):

    x^(k)    = h y(k)
    b(k)     = sgn(x(k) - x^(k-1)), sgn(0) = 1; on air a negative b(k) is the bit 1, any other the bit 0
    alpha    = 1 when J of the last K output bits, b(k) included, are equal, else 0
    delta(k) = min(delta(k-1) + delta_min, delta_max) when alpha = 1, else max(beta delta(k-1), delta_min)
    y^(k)    = x^(k-1) + b(k) delta(k)
    y(k)     = y^(k) clamped to y_min .. y_max

The specification leaves open the initial state (here y = 0, delta = delta_min, and alpha = 0 until K bits exist),
the output instant of the decoder (here x^(k) after bit k) and the converters between the 8 kHz PCM of the host and
the 64 kHz codec clock: it only asks for negligible power above 4 kHz at the codec input and a 4 to 32 kHz output
band 20 dB below the 0 to 4 kHz maximum (section 9.4.2). The converters here are one linear-phase Kaiser-windowed
sinc. No bit exactness with a headset chip is claimed.

Signals are float64 in 16-bit units (full scale 32768).
"""
import numpy as np
from scipy.signal import firwin, kaiser_beta, resample_poly

PCM_SAMPLE_RATE_HZ = 8000
CLOCK_HZ = 64000

# Table 9.2 (64 kb/s, 16-bit accumulator).
ACCUMULATOR_DECAY = 1 - 1 / 32          # h
STEP_DECAY = 1 - 1 / 1024               # beta
RUN_BITS = 4                            # J = K = 4: the last four bits are equal
MINIMUM_STEP = 10.0                     # delta_min
MAXIMUM_STEP = 1280.0                   # delta_max
MINIMUM_ACCUMULATOR = -32768.0          # y_min
MAXIMUM_ACCUMULATOR = 32767.0           # y_max

_RUN_MASK = (1 << RUN_BITS) - 1

# The converters between the PCM rate and the codec clock.
_CONVERTER_TAPS = 401
_CONVERTER_CUTOFF_HZ = 3750.0
_CONVERTER_STOP_BAND_DB = 84.0
_CONVERTER = firwin(_CONVERTER_TAPS, _CONVERTER_CUTOFF_HZ, window=("kaiser", kaiser_beta(_CONVERTER_STOP_BAND_DB)),
                    fs=CLOCK_HZ)


def _track(values):
    """The encoder's x^(k) for the samples `values`, a list of floats: the codec's whole arithmetic, one bit per sample.

    This loop is most of the time of a narrowband row, so it does only what the output needs. `run` counts the equal
    bits that end the output, positive for ones and negative for zeros: J = K, so alpha = 1 exactly when it reaches
    `RUN_BITS`. A bit of 1 means x(k) < x^(k-1), so its y^(k) = x^(k-1) - delta(k) can only leave the accumulator at
    the lower end, and a bit of 0 only at the upper end: x^ never exceeds h times an end of the range, and h y_max is
    further from that end than any step is from zero.
    """
    # Locals: a global name is looked up again for every sample.
    run_bits, step_decay, accumulator_decay = RUN_BITS, STEP_DECAY, ACCUMULATOR_DECAY
    minimum_step, maximum_step = MINIMUM_STEP, MAXIMUM_STEP
    minimum_accumulator, maximum_accumulator = MINIMUM_ACCUMULATOR, MAXIMUM_ACCUMULATOR
    tracked = []
    keep = tracked.append
    predicted, step, run = 0.0, minimum_step, 0
    # The loop clamps with `if`: calls of `min` and `max` per sample would slow a row down considerably.
    for value in values:
        if value < predicted:
            run = run + 1 if run > 0 else 1
            if run >= run_bits:
                step += minimum_step
                if step > maximum_step:
                    step = maximum_step
            else:
                step *= step_decay
                if step < minimum_step:
                    step = minimum_step
            predicted -= step
            if predicted < minimum_accumulator:
                predicted = minimum_accumulator
        else:
            run = run - 1 if run < 0 else -1
            if -run >= run_bits:
                step += minimum_step
                if step > maximum_step:
                    step = maximum_step
            else:
                step *= step_decay
                if step < minimum_step:
                    step = minimum_step
            predicted += step
            if predicted > maximum_accumulator:
                predicted = maximum_accumulator
        predicted *= accumulator_decay
        keep(predicted)
    return np.array(tracked, dtype=np.float64)


def encode(samples):
    """Encode a signal sampled at the codec clock, one bit per sample.

    Returns `(bits, tracked)`: the wire bits (uint8, in generation order) and the encoder's x^(k), which is the
    signal the decoder rebuilds from those bits.
    """
    values = np.asarray(samples, dtype=np.float64)
    tracked = _track(values.tolist())
    # b(k) compares x(k) with x^(k-1), which is 0 before the first sample.
    previous = np.concatenate(([0.0], tracked))[:len(tracked)]
    return (values < previous).astype(np.uint8), tracked


def decode(bits):
    """The signal x^ at the codec clock that the wire bits describe: the same accumulator and step control."""
    values = np.asarray(bits, dtype=np.uint8).tolist()
    output = [0.0] * len(values)
    accumulator, step, history = 0.0, MINIMUM_STEP, 0
    for k, bit in enumerate(values):
        history = ((history << 1) | bit) & _RUN_MASK
        if k + 1 >= RUN_BITS and (history == 0 or history == _RUN_MASK):
            step += MINIMUM_STEP
            if step > MAXIMUM_STEP:
                step = MAXIMUM_STEP
        else:
            step *= STEP_DECAY
            if step < MINIMUM_STEP:
                step = MINIMUM_STEP
        predicted = ACCUMULATOR_DECAY * accumulator
        accumulator = predicted - step if bit else predicted + step
        if accumulator > MAXIMUM_ACCUMULATOR:
            accumulator = MAXIMUM_ACCUMULATOR
        elif accumulator < MINIMUM_ACCUMULATOR:
            accumulator = MINIMUM_ACCUMULATOR
        output[k] = ACCUMULATOR_DECAY * accumulator
    return np.array(output)


def round_trip(samples):
    """Send 8 kHz PCM over a CVSD link: up to the codec clock, through the codec and back. Same length, no delay."""
    factor = CLOCK_HZ // PCM_SAMPLE_RATE_HZ
    clocked = resample_poly(np.asarray(samples, dtype=np.float64), factor, 1, window=_CONVERTER)
    # The encoder's tracked signal is the decoder's output, so the bits are neither formed nor decoded.
    return resample_poly(_track(clocked.tolist()), 1, factor, window=_CONVERTER)
