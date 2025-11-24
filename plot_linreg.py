import matplotlib.pyplot as plt
import numpy as np


def run_plot():
    x = np.array([10, 20, 30, 40, 50])
    y = np.array([10.1, 20.2, 30.3, 40.4, 50.5])
    
    m, b = np.polyfit(x, y, 1)
    print(m, b)
    
    xlin = np.linspace(min(x), max(x), 100)
    ylin = m * xlin + b

    plt.scatter(x, y, color='black')
    plt.plot(xlin, ylin, color='red')
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True)
    plt.show()


if __name__ == '__main__':
    run_plot()
