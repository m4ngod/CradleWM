"""Run after installing cradlewm or with the repository root on PYTHONPATH."""
import numpy as np

from cradlewm.learning import learn_clock, learn_revised


def measure_pair(paths):
    """Return two readings of a device sensitive to its first action."""
    return 100.0 * paths[:, 6]


def main():
    short = np.array([[0, 1, 2, 3], [3, 2, 1, 0]])
    long = np.column_stack([short, short[::-1]])

    # These are separate runs with independent acquisition protocols.
    forecast, trace = learn_revised(measure_pair, price=0.004)
    print("Measurement pairs used", trace["pairs"])
    print("Memory, interaction, repeatability flags", trace["flags"])
    for used, value, go in trace["log"]:
        print(f"After {used} pairs, estimated gain per pair {value:.6f}, continue {go}")
    print("Four-action contrast", forecast(short)[0])

    aligned, calibration = learn_clock(measure_pair)
    print("Calibrated time reference", calibration["clock"])
    print("Eight-action contrast", aligned(long)[0])
    print("First four actions alone", aligned(short)[0])


if __name__ == "__main__":
    main()
