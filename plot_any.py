import matplotlib.pyplot as plt
import numpy as np


def function(x):
    return x


def run_plot():
    values = 4096
    x = np.linspace(0, values - 1, values)
    y = function(x)

    plt.figure(figsize=(10, 6))
    plt.plot(x, y)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True)
    plt.show()


if __name__ == '__main__':
    run_plot()
