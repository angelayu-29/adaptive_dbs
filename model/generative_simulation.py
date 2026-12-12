
import runpy
import numpy as np
import matplotlib.pyplot as plt

# Load the original research function
module = runpy.run_path("model/0_simulate_data_demo.py")
make_signals = module["make_signals_in_freq_bands"]

# Generate synthetic beta oscillations
epochs = make_signals(
    n_seeds=1,
    n_targets=1,
    freq_band=(20, 26),
    n_epochs=1,
    n_times=3000,
    sfreq=100,
    snr=1.0,
    connection_delay=5,
    rng_seed=42
)

# Extract one channel
data = epochs.get_data()
signal = data[0, 0, :]

# Create time values
time = np.arange(len(signal)) / 100

# Give the signal a consistent amplitude scale
signal = signal / np.std(signal)

# Create an amplitude envelope
amplitude = np.ones(len(signal))

# Make beta activity stronger from 10 to 13 seconds
amplitude[1000:1300] = 3.0

# Make beta activity stronger from 20 to 22 seconds
amplitude[2000:2200] = 2.5

# Apply the amplitude changes
burst_signal = signal * amplitude

rng = np.random.default_rng(123)

# Generate random measurement noise
noise = rng.normal(
    loc=0,
    scale=1.0,
    size=len(signal)
)

# Add noise to the brain recording
noisy_signal = burst_signal + noise

# Normalize the original signal
signal = signal / np.std(signal)

# Step 2: Add two artificial beta bursts
amplitude = np.ones(len(signal))
amplitude[1000:1300] = 3.0   # 10-13 seconds
amplitude[2000:2200] = 2.5   # 20-22 seconds

burst_signal = signal * amplitude

# Step 3: Add measurement noise
rng = np.random.default_rng(123)
noise = rng.normal(0, 1.0, len(signal))
noisy_signal = burst_signal + noise

# Plot all three signals
fig, axes = plt.subplots(
    3, 1, figsize=(12, 9), sharex=True
)

axes[0].plot(time, signal, color="blue")
axes[0].set_title("Step 1: Original Beta Oscillations")

axes[1].plot(time, burst_signal, color="green")
axes[1].set_title("Step 2: Beta Oscillations with Bursts")

axes[2].plot(time, noisy_signal, color="red")
axes[2].set_title("Step 3: Beta Oscillations with Bursts and Noise")

for ax in axes:
    ax.axvspan(10, 13, color="orange", alpha=0.15)
    ax.axvspan(20, 22, color="orange", alpha=0.15)
    ax.set_ylabel("Amplitude")
    ax.set_xlim(0, 30)

axes[2].set_xlabel("Time (seconds)")

plt.tight_layout()
#plt.show()


# Square the noisy signal
squared_signal = noisy_signal ** 2

# Moving average over 50 samples (0.5 seconds)
window = 50
beta_power = np.convolve(
    squared_signal,
    np.ones(window) / window,
    mode="same"
)

# Plot estimated activity
plt.figure(figsize=(12, 4))
plt.plot(time, beta_power)
plt.xlabel("Time (seconds)")
plt.ylabel("Estimated signal power")
plt.title("Estimated Power Over Time")
#plt.show()


threshold = 3.0

# 1 means DBS ON; 0 means DBS OFF
stimulation = (beta_power > threshold).astype(int)

plt.figure(figsize=(12, 5))

plt.subplot(2, 1, 1)
plt.plot(time, beta_power)
plt.axhline(
    threshold,
    color="red",
    linestyle="--",
    label="Threshold"
)
plt.ylabel("Estimated power")
plt.legend()

plt.subplot(2, 1, 2)
plt.plot(time, stimulation)
plt.ylim(-0.1, 1.1)
plt.ylabel("DBS ON/OFF")
plt.xlabel("Time (seconds)")

plt.tight_layout()
plt.show()
