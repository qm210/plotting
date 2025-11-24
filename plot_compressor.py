import math
from dataclasses import dataclass
from time import perf_counter
from typing import Iterable, Optional

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import numpy as np
from numpy.typing import NDArray

CONST_20_OVER_LN10 = 20 / math.log(10)

# globale switches
USE_SOINTU_IMPLEMENTATION = False
USE_LINEAR_ENVELOPE_FOLLOWER = False


# 1/4 vong normalobalo reicht für hier vermutlich
SAMPLERATE = 44100 / 4


@dataclass
class GlobalParams:
    # input signal parameters:
    time_seconds: float = 2.0
    sine_frequency: float = 1
    # overwrites for all compressors
    threshold: float = 0.5
    # add as needed, this is just POC
    # .....

    @property
    def n_samples(self):
        return int(self.time_seconds * SAMPLERATE)

    def time_linspace(self):
        return np.linspace(0, self.time_seconds, self.n_samples)


@dataclass
class ParamSet:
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

    def title(self, frequency):
        half_period_sec = 0.5 / frequency
        ratio = self.ratio if not math.isinf(self.ratio) else "$\\infty$"
        return (
            f"({ratio}:1) / A={self.attack_ms}, "
            f"R={self.release_ms} / THR={self.threshold} / "
            f"$T_{{halfsin}}$={half_period_sec:.2f}"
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

    inverse_ratio_minus_one: float
    length_minus_window: int
    measured_seconds: Optional[float] = None

    def __init__(self, signal: NDArray[np.float64], params: ParamSet) -> None:
        self.input_signal = signal
        self.params = params
        self.length_minus_window = len(signal) - params.n_window
        self.inverse_ratio_minus_one = 1 / params.ratio - 1
        self.output_signal = np.zeros_like(signal)
        self.is_releasing = np.zeros_like(signal)
        self.linearized_state = np.zeros_like(signal)
        self.gain = np.ones_like(signal)
        self.measured_seconds = None
        self.process()

    def update(self, signal, params):
        self.input_signal = signal
        self.params = params
        self.length_minus_window = len(signal) - params.n_window
        self.inverse_ratio_minus_one = 1 / params.ratio - 1


    def process(self):
        measure_start = perf_counter()
        if USE_SOINTU_IMPLEMENTATION:
            self.do_the_sointu_thing()
        elif USE_LINEAR_ENVELOPE_FOLLOWER:
            self.do_the_thing()
        else:
            self.do_the_thing_in_db()
        self.measured_seconds = perf_counter() - measure_start

    def do_the_thing(self):
        # based on https://www.musicdsp.org/en/latest/Effects/169-compressor.html
        p = self.params
        attack_coeff, release_coeff = p.smoothing_coefficients()
        input_rms = self.input_rms()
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
        attack_coeff, release_coeff = p.smoothing_coefficients()
        input_rms_db = self.to_db(self.input_rms())
        threshold_db = self.to_db(p.threshold)
        env_db = 0
        for s, rms_db in enumerate(input_rms_db):
            is_attacking = rms_db > env_db
            smoothing = (attack_coeff if is_attacking
                         else release_coeff)
            # these people do the smoothing on the delta_db, not the rms_db.
            # looks fishy, but we'll see about that.
            env_db = (1 - smoothing) * rms_db + smoothing * env_db
            gain_db = ((env_db - threshold_db) * self.inverse_ratio_minus_one
                       if env_db > threshold_db else 0)
            gain = self.to_linear(gain_db)
            if gain > 1:
                gain = 1
            self.gain[s] = gain
            self.output_signal[s] = gain * self.input_signal[s]
            self.linearized_state[s] = self.to_linear(env_db)
            # push that down on the graphs, it still represents a boolean
            self.is_releasing[s] = self.tristate_value(is_attacking, gain)

    def do_the_sointu_thing(self):
        # similar to the linear method, but let's see what Sointu actually does:
        """
        case opCompressor:
            signalLevel := stack[l-1] * stack[l-1] // square the signal to get power
            currentLevel := unit.state[0]
            paramIndex := 0 // compressor attacking
            if signalLevel < currentLevel {
                paramIndex = 1 // compressor releasing
            }
            alpha := nonLinearMap(params[paramIndex]) // map attack or release to a smoothing coefficient
            currentLevel += (signalLevel - currentLevel) * alpha
            unit.state[0] = currentLevel
            var gain float32 = 1
            if threshold2 := params[3] * params[3]; currentLevel > threshold2 {
                gain = float32(math.Pow(float64(threshold2/currentLevel), float64(params[4]/2)))
            }
            gain /= params[2] // apply inverse gain
            stack = append(stack, gain)

        NOTE: Sointu Parameters should map to ours here as:
        params[0, 1]: "attack" "release"
        	alpha := math.Pow(2, -24*float64(v)/128) // alpha is the "smoothing factor" of first order low pass iir
         	sec := -1 / (44100 * math.Log(1-alpha))  // from smoothing factor to time constant, https://en.wikipedia.org/wiki/Exponential_smoothing
         	return engineeringTime(sec)
        -> alpha = 1 - smoothing_coefficient each
        params[2]: "invgain"
        -> equals 1 for us (we don't use make-up-gain)
        params[3]: "threshold"
            20*math.Log10(float64(v)/128)
        -> this is supposed to be in dB? interesting, means that all samples are dB in Sointu!
        params[4]: "ratio"
            return formatFloat(1 - float64(v)/128)
        -> ratio = 1/params.ratio (ranging from 0 .. 1)
        """
        p = self.params
        attack_coeff, release_coeff = p.smoothing_coefficients()
        # signalLevel := stack[l-1] * stack[l-1] // square the signal to get power
        input_power = self.input_mean_square()
        threshold_power = math.pow(p.threshold, 2.)
        # return formatFloat(1 - float64(v)/128)
        env = 0
        for s, power in enumerate(input_power):
            # paramIndex := 0 // compressor attacking
            # if signalLevel < currentLevel {
            #     paramIndex = 1 // compressor releasing
            # }
            # alpha := nonLinearMap(params[paramIndex]) // map attack or release to a smoothing coefficient
            is_attacking = power >= env
            smoothing = (attack_coeff if is_attacking
                         else release_coeff)
            # currentLevel += (signalLevel - currentLevel) * alpha
            # unit.state[0] = currentLevel
            # -> cf. above, their alpha equals (1 - smoothing) for us
            env += (power - env) * (1 - smoothing)
            # var gain float32 = 1
            # if threshold2 := params[3] * params[3]; currentLevel > threshold2 {
            #     gain = float32(math.Pow(float64(threshold2/currentLevel), float64(params[4]/2)))
            # }
            # gain /= params[2] // apply inverse gain
            gain = (math.pow(threshold_power / env, 0.5/p.ratio)
                    if env > p.threshold else 1)
            if gain > 1:
                gain = 1
            # stack = append(stack, gain)
            # <-- NOTE: Sointu "compressor" does not actually compress,
            #           it is just the gain calculator, intended to be used with "mulp"!
            self.gain[s] = gain
            self.output_signal[s] = gain * self.input_signal[s]
            self.linearized_state[s] = math.sqrt(env)
            # push that down on the graphs, it still represents a boolean
            self.is_releasing[s] = self.tristate_value(is_attacking, gain)

    def input_rms(self):
        # for window_size == 1, this equals abs(sample)
        return np.sqrt(self.input_mean_square())

    def input_mean_square(self):
        # for window_size == 1, this equals sample**2,
        # which is what sointu uses, without any sqrt O_o
        indices = np.arange(len(self.input_signal))
        return np.vectorize(self.input_mean_square_for)(indices)

    def input_mean_square_for(self, index):
        if index >= self.length_minus_window:
            samples = self.input_signal[index:]
            samples = np.pad(samples, (0, index + self.length_minus_window))
        else:
            samples = self.input_signal[index: index + self.params.n_window]
        return np.mean(samples**2)

    @staticmethod
    def to_db(linear):
        # constant offset to avoid log(0) = -infinity
        return np.log(linear + 1e-10) * CONST_20_OVER_LN10

    @staticmethod
    def to_linear(db):
        return np.exp(db / CONST_20_OVER_LN10)

    @staticmethod
    def tristate_value(is_attacking, gain):
        # I want a simple step function to view the current effect:
        # - bottom: we are attacking and reducing gain
        # - center: we are at full gain
        # - top:    we are releasing, but still reducing gain
        h = 0.15
        y_release = -1 + h
        return y_release - h * (2 * is_attacking if gain != 1 else 1)


def initialize_compressors(params, global_params, run_instantly=False):
    time_samples = global_params.time_linspace()
    compressors = [
        Compressor(
            signal=np.sin(time_samples * global_params.sine_frequency * 2 * np.pi),
            params=param,
        )
        for param in params
    ]
    return compressors, time_samples


def on_move_slider(figure, value_text, global_params, frequency=None, threshold=None):
    if frequency is not None:
        global_params.sine_frequency = frequency
        value_text.set_text(f"Freq = {global_params.sine_frequency} Hz",)
    if threshold is not None:
        global_params.threshold = threshold
        value_text.set_text(f"Threshold = {global_params.threshold}", )
    figure.canvas.draw_idle()


def on_release_slider(event, compressors):
    pass



def plot(params: Iterable[ParamSet], global_params: GlobalParams, columns=1, initialize=True):
    if initialize:
        compressors, time_sec = initialize_compressors(params, global_params)
        rows = math.ceil(len(compressors) / columns)
        fig, axes = plt.subplots(rows, columns, figsize=(15, 10))

    lines = {
        "signal": None,
        "compressed": None,
        "gain": None,
        "envelope": None,
        "tristate": None,
        "threshold": None
    }

    for ax, compressor in zip(axes.flat, compressors):
        lines["signal"], = ax.plot(time_sec, compressor.input_signal, color="black", linestyle="--")
        lines["compressed"], = ax.plot(time_sec, compressor.output_signal, color="red")
        lines["gain"], = ax.plot(time_sec, compressor.gain, color="darkred", linestyle="--")
        lines["envelope"], = ax.plot(time_sec, compressor.linearized_state, color="#00000033")
        lines["tristate"], = ax.plot(time_sec, compressor.is_releasing, color="orange")
        for y in (compressor.params.threshold, -compressor.params.threshold):
            lines["threshold"] = ax.axhline(y=y, color="#FF880088", linestyle="--")
        ax.set_title(
            compressor.params.title(global_params.sine_frequency)
        )
        ax.grid(True)

    mean_execution_seconds = np.mean(np.array([
        compressor.measured_seconds
        for compressor in compressors
    ]))
    print("Average Compressor Evaluation took", mean_execution_seconds,
          "seconds, i.e.", mean_execution_seconds / len(time_sec),
          "seconds per Sample, which we had", len(time_sec), "of.")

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
               bbox_to_anchor=(0.03, 0.05),
               ncol=6,
               fontsize="large")
    plt.tight_layout(rect=(0, 0.1, 1, 1))

    slider_ax = fig.add_axes((0.1, 0.05, 0.7, 0.03))
    freq_slider = Slider(slider_ax,
                         'Frequency',
                         valmin=0.1,
                         valmax=10,
                         valinit=global_params.sine_frequency)
    freq_slider_text = axes.text(0.8, 0.05,
                                 f"Freq = {global_params.sine_frequency} Hz",
                                 transform=axes.transAxes)
    threshold_slider = Slider(slider_ax,
                              'Threshold',
                              valmin=0.01,
                              valmax=1,
                              valinit=global_params.threshold)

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
    global_params = GlobalParams(threshold=0.5)
    plot(params, global_params, columns=3)


if __name__ == '__main__':
    run()
