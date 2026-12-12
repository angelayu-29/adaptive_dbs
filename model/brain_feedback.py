
import numpy as np
import matplotlib.pyplot as plt

N = 300
B = np.zeros(N)
U = np.zeros(N)

B[0] = 0.5

for t in range(N - 1):

    # Underlying disease-related activity
    drive = 2.0 if 100 <= t < 200 else 0.5

    # Simple controller (perfect state access for now)
    U[t] = 0 #1 if B[t] > 1.0 else 0

    # Update the brain state
    B[t+1] = max(
        0,
        B[t]
        + 0.05 * (drive - B[t])
        - 0.1 * U[t]
    )

plt.plot(B, label="Simulated beta state")
plt.plot(U, label="DBS ON/OFF", alpha=0.6)
plt.legend()
plt.show()
