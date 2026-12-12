from pathlib import Path
import runpy

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfilt

# settings
FS = 100
DT = 1/FS
DURATION = 30
N = FS * DURATION

NOISE_SD = 0.5
THRESHOLD_PERCENTILE = 99

TAU = 0.4
DBS_STRENGTH = 1.5

FAST_SMOOTHING_SECONDS = 0.15
SLOW_SMOOTHING_SECONDS = 0.5

time = np.arange(N) / FS

# generate beta oscillations (copied from nih study repo)

script = Path(__file__).parent / "0_simulate_data_demo.py"
module = runpy.run_path(str(script))
make_signals = module["make_signals_in_freq_bands"]

epochs = make_signals(
    n_seeds=1,
    n_targets=1,
    freq_band=(20, 26),
    n_epochs=1,
    n_times=N,
    sfreq=FS,
    snr=1.0,
    connection_delay=5,
    rng_seed=42
)

carrier = epochs.get_data()[0, 0, :].copy()

carrier -= np.mean(carrier)
carrier /= np.std(carrier)

# underlying drive
drive = np.full(N, 0.5)

# two periods of elevated beta activity
drive[(time >= 10) & (time < 13)] = 1.8
drive[(time >= 20) & (time < 22)] = 1.6



# THE ACTUAL CLOSED-LOOP SIMULATION !!


def simulate(controller="threshold"):

    if controller not in ("off", "continuous", "threshold", "smoothed"):
        raise ValueError("Unknown controller")

    rng = np.random.default_rng(123)
    noise = rng.normal(0, NOISE_SD, N)

    # Underlying brain state
    B = np.zeros(N)
    B[0] = 0.5

    # Noisy electrical recording
    Y = np.zeros(N)

    # Two estimates of beta power
    P_fast = np.zeros(N)
    P_slow = np.zeros(N)

    # Power estimate used by this controller
    P = np.zeros(N)

    # Stimulation decisions
    U = np.zeros(N)

    # Causal beta-band filter
    sos = butter(
        4, [13, 30],
        btype="bandpass",
        fs=FS,
        output="sos"
    )

    filter_state = np.zeros((sos.shape[0], 2))

    # Two smoothing coefficients
    gamma_fast = 1 - np.exp(
        -DT / FAST_SMOOTHING_SECONDS
    )

    gamma_slow = 1 - np.exp(
        -DT / SLOW_SMOOTHING_SECONDS
    )

    threshold_fast = None
    threshold_slow = None
    threshold = None

    # MAIN CLOSED-LOOP SIMULATION
    for t in range(N - 1):

        # 1. Generate the noisy recording
        Y[t] = (np.sqrt(max(B[t], 0) / 0.5) * carrier[t] + noise[t])

        # 2. Filter the recording
        filtered, filter_state = sosfilt(sos, [Y[t]], zi=filter_state)

        # 3. Calculate instantaneous power
        instant_power = filtered[0] ** 2

        # 4. Update both power estimates
        prev_fast = P_fast[t-1] if t > 0 else 0
        prev_slow = P_slow[t-1] if t > 0 else 0

        P_fast[t] = (gamma_fast * instant_power + (1 - gamma_fast) * prev_fast)

        P_slow[t] = (gamma_slow * instant_power + (1 - gamma_slow) * prev_slow)

        # 5. Calibrate both thresholds at 8 seconds
        if t == 8 * FS:
            threshold_fast = np.percentile( P_fast[FS:8*FS], THRESHOLD_PERCENTILE)

            threshold_slow = np.percentile(P_slow[FS:8*FS], THRESHOLD_PERCENTILE)

        # 6. Select the controller's power estimate
        if controller == "smoothed":
            P[t] = P_slow[t]
            threshold = threshold_slow
        else:
            P[t] = P_fast[t]
            threshold = threshold_fast

        # 7. Decide whether DBS is ON or OFF
        # All controllers stay OFF for the first 8 seconds

        if t < 8 * FS:
            U[t] = 0

        elif controller == "off":
            U[t] = 0

        elif controller == "continuous":
            U[t] = 1

        elif threshold is not None and P[t] > threshold:
            U[t] = 1

        else:
            U[t] = 0

        # 8. Update the underlying brain state
        natural_change = (drive[t] - B[t]) / TAU
        stimulation_effect = DBS_STRENGTH * U[t]

        B[t+1] = max(
            0,
            B[t] + DT * (
                natural_change - stimulation_effect
            )
        )

    # Complete the final recording sample
    Y[-1] = (
        np.sqrt(max(B[-1], 0) / 0.5) * carrier[-1]
        + noise[-1]
    )

    filtered, filter_state = sosfilt(
        sos, [Y[-1]], zi=filter_state
    )

    P_fast[-1] = (
        gamma_fast * filtered[0] ** 2
        + (1 - gamma_fast) * P_fast[-2]
    )

    P_slow[-1] = (
        gamma_slow * filtered[0] ** 2
        + (1 - gamma_slow) * P_slow[-2]
    )

    if controller == "smoothed":
        P[-1] = P_slow[-1]
    else:
        P[-1] = P_fast[-1]

    U[-1] = U[-2]

    return B, Y, P, U, threshold

# compare DBS on/off


# Run all four controllers
controllers = [
    "off",
    "continuous",
    "threshold",
    "smoothed"
]

results = {}

for name in controllers:
    results[name] = simulate(controller=name)



# plotting

fig, axes = plt.subplots(
    3, 1, figsize=(12, 10), sharex=True
)

colors = {
    "off": "gray",
    "continuous": "red",
    "threshold": "blue",
    "smoothed": "green"
}

# Graph 1: Compare underlying brain states
for name in controllers:
    B, Y, P, U, threshold = results[name]

    axes[0].plot(
        time, B,
        label=name,
        color=colors[name]
    )

axes[0].plot(
    time, drive,
    label="Underlying drive",
    color="black",
    linestyle=":",
    alpha=0.5
)

axes[0].set_title("Brain State: Controller Comparison")
axes[0].set_ylabel("Modeled beta activity")
axes[0].legend()


# Graph 2: Compare power estimates
for name in ["threshold", "smoothed"]:
    B, Y, P, U, threshold = results[name]

    axes[1].plot(
        time, P,
        label=f"{name} power estimate",
        color=colors[name]
    )

    axes[1].axhline(
        threshold,
        color=colors[name],
        linestyle="--",
        alpha=0.7
    )

axes[1].set_title("Estimated Beta Power")
axes[1].set_ylabel("Estimated power")
axes[1].legend()


# Graph 3: Adaptive stimulation decisions
for name in ["threshold", "smoothed"]:
    B, Y, P, U, threshold = results[name]

    axes[2].step(
        time, U,
        where="post",
        label=name,
        color=colors[name],
        alpha=0.8
    )

axes[2].set_title("Adaptive DBS Decisions")
axes[2].set_ylabel("ON / OFF")
axes[2].set_ylim(-0.1, 1.1)
axes[2].set_xlabel("Time (seconds)")
axes[2].legend()


# Highlight elevated-drive periods
for ax in axes:
    ax.axvspan(10, 13, color="orange", alpha=0.10)
    ax.axvspan(20, 22, color="orange", alpha=0.10)
    ax.axvline(8, color="gray", linestyle=":", alpha=0.6)
    ax.set_xlim(0, DURATION)

plt.tight_layout()
plt.show()


# print results
start = 8 * FS

print("\n--- CONTROLLER COMPARISON ---")

print(
    f"{'Controller':<14}"
    f"{'Beta burden':>14}"
    f"{'Stimulation %':>16}"
    f"{'Switches':>12}"
)

for name in controllers:

    B, Y, P, U, threshold = results[name]

    # Exclude the initial calibration period
    b = B[start:]
    u = U[start:]

    # Excess beta activity above target state 1.0
    beta_burden = np.mean(
        np.maximum(b - 1.0, 0)
    )

    # Fraction of time stimulation is active
    stimulation_pct = np.mean(u) * 100

    # Number of ON/OFF transitions
    switches = np.count_nonzero(np.diff(u))

    print(
        f"{name:<14}"
        f"{beta_burden:>14.3f}"
        f"{stimulation_pct:>16.1f}"
        f"{switches:>12d}"
    )






