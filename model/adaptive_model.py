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

SMOOTHING_SECONDS = 0.15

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

def simulate(dbs_enabled=True):

    rng = np.random.default_rng(123)
    noise = rng.normal(0, NOISE_SD, N)

    # underlying brain state, aka what the brain "wants" to do without DBS
    B = np.zeros(N)
    B[0] = 0.5

    #noise
    Y = np.zeros(N)
    #estimated beta power
    P = np.zeros(N)
    #stimulation decisions (on/off)
    U = np.zeros(N)

    #simple beta-band filter
    sos = butter(4, [13, 30], btype = "bandpass", fs = FS, output = "sos")

    #filter memory -- stores info from past samples
    filter_state = np.zeros((sos.shape[0], 2))

    #exponential smooting coefficient
    gamma = 1 - np.exp(-DT / SMOOTHING_SECONDS)
    threshold = None

    # MAIN FEEDBACK LOOP!!

    for t in range(N-1):

        # generate curr recording
        Y[t] = (np.sqrt(max(B[t], 0)/0.5) * carrier[t] + noise[t])

        # apply simple beta-band filter
        filtered, filter_state = sosfilt(sos, [Y[t]], zi = filter_state)

        instant_power = filtered[0] ** 2
        previous_power = P[t-1] if t > 0 else 0

        P[t] = (gamma * instant_power + (1 - gamma) * previous_power)

        # calibrate threshold after 8 seconds
        if t == 8 * FS:
            baseline = P[FS: 8 * FS]
            threshold = np.percentile(baseline, THRESHOLD_PERCENTILE)

        # whether to stimulate
        if (dbs_enabled and threshold is not None and P[t] > threshold):
            U[t] = 1
        else:
            U[t] = 0

        # update the brain state
        natural_change = ((drive[t] - B[t]) / TAU)
        stimulation_effect = DBS_STRENGTH * U[t]

        B[t+1] = max(0, B[t] + DT * (natural_change - stimulation_effect))

    Y[-1] = (np.sqrt(max(B[-1], 0) / 0.5) * carrier[-1] + noise [-1])

    filtered, filter_state = sosfilt(sos, [Y[-1]], zi = filter_state)

    P[-1] = (gamma * filtered[0] ** 2 + (1 - gamma) * P[-2])
    U[-1] = U[-2]

    return B, Y, P, U, threshold

# compare DBS on/off

B_off, Y_off, P_off, U_off, _ = simulate(dbs_enabled=False)

B_on, Y_on, P_on, U_on, threshold = simulate(dbs_enabled=True)

# plot results! 
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

# graph 1: underlying beta state
axes[0].plot(time, B_off, label="DBS disabled", color="gray")
axes[0].plot(time, B_on, label="Adaptive DBS", color="blue")
axes[0].plot(time, drive, label="Underlying drive", color="green", linestyle=":", alpha=0.6)

axes[0].set_title("Simulated Brain State")
axes[0].set_ylabel("Beta state")
axes[0].legend()


# graph 2: estimated beta power
axes[1].plot(time, P_on, color="purple", label="Estimated beta power")
axes[1].axhline(threshold, color="red", linestyle="--", label="Threshold")

axes[1].set_title("What the Controller Measures")
axes[1].set_ylabel("Estimated power")
axes[1].legend()


# graph 3: DBS ON/OFF
axes[2].step(time, U_on, where="post", color="orange")

axes[2].set_title("Adaptive DBS Decisions")
axes[2].set_ylabel("ON / OFF")
axes[2].set_ylim(-0.1, 1.1)
axes[2].set_xlabel("Time (seconds)")


# Highlight the introduced elevated-drive periods
for ax in axes:
    ax.axvspan(10, 13, color="orange", alpha=0.10)
    ax.axvspan(20, 22, color="orange", alpha=0.10)
    ax.axvline(8, color="gray", linestyle=":", alpha=0.6)
    ax.set_xlim(0, DURATION)

plt.tight_layout()
plt.show()

# print results
start = 8 * FS

beta_burden_off = np.mean(np.maximum(B_off[start:] - 1.0, 0))
beta_burden_on = np.mean(np.maximum(B_on[start:] - 1.0, 0))

stimulation_fraction = np.mean(U_on[start:])

print(f"Threshold: {threshold:.3f}")
print(f"DBS OFF beta burden: {beta_burden_off:.3f}")
print(f"Adaptive DBS beta burden: {beta_burden_on:.3f}")
print(f"Stimulation ON: {stimulation_fraction*100:.1f}%")

burst_mask = (((time >= 10) & (time < 13)) | ((time >= 20) & (time < 22)))






