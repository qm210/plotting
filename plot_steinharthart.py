import matplotlib.pyplot as plt
import numpy as np
from math import log


def function(x):
    v_cc = 3.9
    one_over_T0 = 1. / (273.15 + 25)
    one_over_B = 1. / 3900.
    R0 = 10000
    adc_coeff = 0.008
    R_other = 15000
    coeff = v_cc * adc_coeff * R_other

    if x == 0:
        return 0
    R = (coeff / x - 1) * R_other  # neglect other smaller constants
    if R <= 0:
        return 0
    return 1. / (one_over_T0 + one_over_B * log(R/R0))


def run_plot():
    values = 4096
    x = np.linspace(0, values - 1, values)
    y = np.vectorize(function)(x)

    plt.figure(figsize=(10, 6))
    plt.plot(x, y)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True)
    plt.show()


if __name__ == '__main__':
    run_plot()
