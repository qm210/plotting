import math
from dataclasses import dataclass
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

USE_LINEAR_ENVELOPE_FOLLOWER = False
CONST_20_OVER_LN10 = 8.6859

# reicht für hier
SAMPLERATE = 100


@dataclass
class ParamSet:
    # input signal parameters:
    sine_frequency: float = 1
    # compressor parameters:
    #   attack & release given as envelope smoothing ratios
    #   i.e. <their value> = exp(-1/(samplerate * time_equivalent))
    #                        -> 0 at time_equivalent == 0
    threshold: float = 0.5
    ratio: float = float('inf')
    attack_ms: float = 0
    release_ms: float = 0
    # lookahead <n_window> samples for RMS averaging:
    n_window: int = 1

    def title(self):
        half_period_ms = 0.5 / self.sine_frequency
        ratio = self.ratio if not math.isinf(self.ratio) else "$\\infty$"
        return (
            f"({ratio}:1) / A={self.attack_ms}, "
            f"R={self.release_ms} / THR={self.threshold} / "
            f"$T_{{halfsin}}$={half_period_ms:.2f}"
        )

    def smoothing_coefficients(self):
        return self.smoothing_coeff(self.attack_ms), self.smoothing_coeff(self.release_ms)

    @staticmethod
    def smoothing_coeff(ms_value: float):
        return (math.exp(-1.0 / (SAMPLERATE * ms_value))
                if ms_value > 0 else 0)

class Compressor:
    input_signal: NDArray[np.float64]
    params: ParamSet

    output_signal: NDArray[np.float64]
    gain: NDArray[np.float64]
    linearized_state: NDArray[np.float64]
    is_releasing: NDArray[np.float64]

    threshold_db: float
    inverse_ratio_minus_one: float
    length_minus_window: int

    def __init__(self, signal: NDArray[np.float64], params: ParamSet) -> None:
        self.input_signal = signal
        self.params = params
        self.length_minus_window = len(signal) - params.n_window
        self.threshold_db = self.to_db(params.threshold)
        self.inverse_ratio_minus_one = 1 / params.ratio - 1

        self.output_signal = np.zeros_like(signal)
        self.is_releasing = np.zeros_like(signal)
        self.linearized_state = np.zeros_like(signal)
        self.gain = np.ones_like(signal)

        measure_start = perf_counter()
        if USE_LINEAR_ENVELOPE_FOLLOWER:
            self.do_the_thing()
        else:
            self.do_the_thing_in_db()
        self.measured_seconds = perf_counter() - measure_start

    def do_the_thing(self):
        # based on https://www.musicdsp.org/en/latest/Effects/169-compressor.html
        p = self.params
        input_rms = self.input_rms()
        attack_coeff, release_coeff = p.smoothing_coefficients()
        env = 0
        for s, rms in enumerate(input_rms):
            is_attacking = rms > env
            smoothing = (attack_coeff if is_attacking
                         else release_coeff)
            # smoothing:
            # ~ 0 -> envelope close to (rms - threshold)
            # ~ 1 -> envelope hardly changes
            env = (1 - smoothing) * rms + smoothing * env
            gain = (math.pow(env / p.threshold, self.inverse_ratio_minus_one)
                    if env > p.threshold else 1)
            self.gain[s] = gain
            self.output_signal[s] = gain * self.input_signal[s]
            self.linearized_state[s] = env
            # push that down on the graphs, it still represents a boolean
            self.is_releasing[s] = self.tristate_value(is_attacking, gain)

    def do_the_thing_in_db(self):
        # based on https://www.musicdsp.org/en/latest/Effects/169-compressor.html
        p = self.params
        input_rms_db = self.to_db(self.input_rms())
        attack_coeff, release_coeff = p.smoothing_coefficients()
        env_db = 0
        for s, rms_db in enumerate(input_rms_db):
            is_attacking = rms_db > env_db
            smoothing = (attack_coeff if is_attacking
                         else release_coeff)
            # these people do the smoothing on the delta_db, not the rms_db.
            # looks fishy, but we'll see about that.
            env_db = (1 - smoothing) * rms_db + smoothing * env_db
            gain_db = ((env_db - self.threshold_db) * self.inverse_ratio_minus_one
                       if env_db > self.threshold_db else 0)
            gain = self.to_linear(gain_db)
            if gain > 1:
                gain = 1
            self.gain[s] = gain
            self.output_signal[s] = gain * self.input_signal[s]
            self.linearized_state[s] = self.to_linear(env_db)
            # push that down on the graphs, it still represents a boolean
            self.is_releasing[s] = self.tristate_value(is_attacking, gain)

    @staticmethod
    def tristate_value(is_attacking, gain):
        return -0.8 - 0.2 * (is_attacking if gain != 1 else 0.5)

    # def do_the_thing_in_db(self):
    #     # based on https://www.musicdsp.org/en/latest/Effects/204-simple-compressor-class-c.html
    #     # as calculating the gain reduction to the dB seems to make more sense than the linear RMS value
    #     rms_db_vector = self.to_db(self.input_rms())
    #     env_db = AVOID_DENORMALS
    #     print("max rms db:", np.max(rms_db_vector))
    #     for s, rms_db in enumerate(rms_db_vector):
    #         delta_db = np.max(
    #             rms_db - self.threshold_db,
    #             0
    #         ) + AVOID_DENORMALS
    #         self.is_attacking[s] = rms_db > env_db
    #         smoothing = (self.params.attack_ms
    #                      if self.is_attacking[s] else
    #                      self.params.release_ms)
    #         env_db = (1 - smoothing) * delta_db + smoothing * env_db
    #         delta_db = env_db - AVOID_DENORMALS
    #         gain_reduction_db = delta_db * self.inverse_ratio_minus_one
    #         gain_reduction = self.to_linear(gain_reduction_db)
    #         self.gain[s] = gain_reduction
    #         linearized_envelope_state = self.to_linear(env_db)
    #         self.linearized_state[s] = linearized_envelope_state
    #         self.output_signal[s] = gain_reduction * self.input_signal[s]

    def input_rms(self):
        indices = np.arange(len(self.input_signal))
        return np.vectorize(self.input_rms_for)(indices)

    def input_rms_for(self, index):
        if index >= self.length_minus_window:
            samples = self.input_signal[index:]
            samples = np.pad(samples, (0, index + self.length_minus_window))
        else:
            samples = self.input_signal[index: index + self.params.n_window]
        # for window_size == 1, this equals abs(sample)
        # could compare with sointu, which uses sample**2 without sqrt O_o
        return np.sqrt(np.mean(samples**2))

    @staticmethod
    def to_db(linear):
        # constant offset to avoid log(0) = -infinity
        return np.log(linear + 1e-25) * CONST_20_OVER_LN10

    @staticmethod
    def to_linear(db):
        return np.exp(db / CONST_20_OVER_LN10)


def plot(params, columns=1, time_seconds=1.0):
    n_samples = int(time_seconds * SAMPLERATE)
    time_sec = np.linspace(0, time_seconds, n_samples)
    compressors = [
        Compressor(
            signal=np.sin(time_sec * param.sine_frequency * 2 * np.pi),
            params=param
        )
        for param in params
    ]
    rows = math.ceil(len(params) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(15, 10))

    line_signal = None
    line_compressed = None
    line_gain = None
    line_envelope = None
    line_tristate = None
    line_threshold = None

    for ax, compressor in zip(axes.flat, compressors):
        line_signal, = ax.plot(time_sec, compressor.input_signal, color="black", linestyle="--")
        line_compressed, = ax.plot(time_sec, compressor.output_signal, color="red")
        line_gain, = ax.plot(time_sec, compressor.gain, color="darkred", linestyle="--")
        line_envelope, = ax.plot(time_sec, compressor.linearized_state, color="#00000033")
        line_tristate, = ax.plot(time_sec, compressor.is_releasing, color="orange")
        for y in (compressor.params.threshold, -compressor.params.threshold):
            line_threshold = ax.axhline(y=y, color="#FFA50088", linestyle=":")
        ax.set_title(compressor.params.title())
        ax.grid(True)

    mean_execution_seconds = np.mean(np.array([
        compressor.measured_seconds / n_samples
        for compressor in compressors
    ]))
    print("Average Compressor Evaluation took", mean_execution_seconds,
          "seconds per Sample, which we had", n_samples, "of.")

    fig.legend([line_signal,
                line_compressed,
                line_gain,
                line_envelope,
                line_tristate,
                line_threshold],
               ["Input Signal",
                "Compressor Output",
                "Gain Reduction",
                "Inner Envelope",
                "Releasing/Attacking?",
                "Threshold"],
               loc="lower left",
               ncol=6,
               fontsize="large")

    plt.tight_layout(rect=(0, 0.05, 1, 1))
    plt.show()


def run():
    fast=0.04
    slow=0.20
    params = [
        ParamSet(attack_ms=0.00, release_ms=0.00),
        ParamSet(attack_ms=0.00, release_ms=fast),
        ParamSet(attack_ms=0.00, release_ms=slow),
        ParamSet(attack_ms=fast, release_ms=0.00),
        ParamSet(attack_ms=fast, release_ms=fast),
        ParamSet(attack_ms=fast, release_ms=slow),
        ParamSet(attack_ms=slow, release_ms=0.00),
        ParamSet(attack_ms=slow, release_ms=fast),
        ParamSet(attack_ms=slow, release_ms=slow),
        ParamSet(attack_ms=slow, release_ms=slow, ratio=2),
        ParamSet(attack_ms=slow, release_ms=slow, ratio=6),
        ParamSet(attack_ms=slow, release_ms=slow, ratio=100)
    ]
    plot(params,
         columns=3,
         time_seconds=2.0)


if __name__ == '__main__':
    run()
