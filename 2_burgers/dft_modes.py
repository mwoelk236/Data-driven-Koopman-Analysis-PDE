"""
Case Study 2 (Burgers' equation): DFT modes of the DFT representation.

Ranks the Fourier modes by their mean energy over the training snapshots and
retains the smallest number that captures 95% of the total energy
(Section 2.3). The retained indices are used by sweep_tolerance.py and
fig_burgers.py.

Outputs
  Test_Trial/num_modes.csv        number of retained modes
  Test_Trial/selected_modes.npy   retained DFT indices, by decreasing energy
"""

import os
import numpy as np

ENERGY_THRESHOLD = 0.95

U_data = np.load(os.path.join("Test_Trial", "U_data.npy"))

energy = np.mean(np.abs(np.fft.fft(U_data, axis=0))**2, axis=1)
idx = np.argsort(energy)[::-1]
cum_energy = np.cumsum(energy[idx]) / np.sum(energy[idx])
num_modes = int(np.searchsorted(cum_energy, ENERGY_THRESHOLD) + 1)
print(f"{num_modes} DFT modes capture {cum_energy[num_modes - 1] * 100:.2f}% of the energy")

np.savetxt(os.path.join("Test_Trial", "num_modes.csv"), np.array([num_modes]), delimiter=",")
np.save(os.path.join("Test_Trial", "selected_modes.npy"), idx[:num_modes])
