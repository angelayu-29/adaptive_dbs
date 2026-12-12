
"""
Adaptive DBS Project
Generate beta activity and detect bursts.

Uses the Binns et al. signal generator.
This is an OFFLINE demonstration, not yet a DBS feedback model.
"""

from pathlib import Path
import runpy

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt


# SETTINGS
FS = 100                       # Samples per second
DURATION = 30                  # Seconds
N = FS * DURATION

BURSTS = [(10, 13, 3.0),      # Start, end, amplitude multiplier
          (20, 22, 2.5)]

NOISE_SD = 1.0
SMOOTHING_SECONDS = 0.3

time = np.arange(N) / FS


# STEP 1: GENERATE BETA OSCILLATIONS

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

signal = epochs.get_data()[0, 0, :].copy()

# Normalize to standard deviation 1
signal = signal / np.std(signal)


# STEP 2: INTRODUCE ARTIFICIAL BETA BURSTS

amplitude = np.ones(N)

# Ground truth: where we deliberately created bursts
true_bursts = np.zeros(N, dtype=bool)

for start, end, multiplier in BURSTS:
    mask = (time >= start) & (time < end)

    amplitude[mask] = multiplier
    true_bursts[mask] = True

burst_signal = signal * amplitude


# STEP 3: ADD MEASUREMENT NOISE

rng = np.random.default_rng(123)

noise = rng.normal(0, NOISE_SD, N)

noisy_signal = burst_signal + noise


# STEP 4: ESTIMATE BETA POWER

# Keep frequencies between 13 and 30 Hz
sos = butter(
    4,
    [13, 30],
    btype="bandpass",
    fs=FS,
    output="sos"
)

# Offline zero-phase filtering
filtered_signal = sosfiltfilt(sos, noisy_signal)

# Estimate power from squared filtered amplitude
instant_power = filtered_signal ** 2

# Smooth over a 0.3-second window
window = max(1, round(SMOOTHING_SECONDS * FS))

beta_power = np.convolve(
    instant_power,
    np.ones(window) / window,
    mode="same"
)


# STEP 5: DETECT BURSTS USING A THRESHOLD

# Calibrate using only the initial 0-8 seconds,
# which contain no deliberately introduced bursts.
baseline_power = beta_power[
    (time >= 1) & (time < 8)
]

# An illustrative, data-derived threshold
threshold = np.percentile(baseline_power, 99)

# 1 = elevated activity detected, 0 = not detected
detected_bursts = beta_power > threshold

# These are hypothetical stimulation decisions.
# They do not yet change the simulated brain.
stimulation = detected_bursts.astype(int)


# PLOT RESULTS

fig, axes = plt.subplots(
    5, 1, figsize=(12, 12), sharex=True
)

axes[0].plot(time, signal, color="blue")
axes[0].set_title("1. Original Beta Oscillations")

axes[1].plot(time, burst_signal, color="green")
axes[1].set_title("2. Artificial Beta Bursts")

axes[2].plot(time, noisy_signal, color="red")
axes[2].set_title("3. Noisy Electrode Signal")

axes[3].plot(time, beta_power, color="purple")
axes[3].axhline(
    threshold,
    color="red",
    linestyle="--",
    label="Detection threshold"
)
axes[3].set_title("4. Estimated Beta Power")
axes[3].legend()

axes[4].step(
    time, stimulation, where="post", color="black"
)
axes[4].set_title("5. Threshold-Based DBS Decisions")
axes[4].set_ylabel("ON / OFF")
axes[4].set_ylim(-0.1, 1.1)

for ax in axes:
    for start, end, _ in BURSTS:
        ax.axvspan(start, end, color="orange", alpha=0.15)
    ax.set_xlim(0, DURATION)

axes[4].set_xlabel("Time (seconds)")

plt.tight_layout()
plt.show()


# SIMPLE DETECTION EVALUATION

tp = np.sum(detected_bursts & true_bursts)
fp = np.sum(detected_bursts & ~true_bursts)
fn = np.sum(~detected_bursts & true_bursts)

precision = tp / (tp + fp) if tp + fp > 0 else 0
recall = tp / (tp + fn) if tp + fn > 0 else 0

print(f"Detection threshold: {threshold:.3f}")
print(f"Precision: {precision:.3f}")
print(f"Recall: {recall:.3f}")
print(f"Stimulation ON: {np.mean(stimulation)*100:.1f}%")
