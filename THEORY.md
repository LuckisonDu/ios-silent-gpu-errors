# How often can the projection check miss a wrong update?

ShadowStep compares the GPU's update ΔW with the CPU's expected update on one random vector r with entries ±1:
it flags the step if ‖(ΔW_gpu − ΔW_cpu)·r‖ > tol · ‖ΔW_cpu·r‖. Let E = ΔW_gpu − ΔW_cpu and say the error has
relative size ρ = ‖E‖_F / ‖ΔW_cpu‖_F = R · tol.

* **One wrong entry, or errors inside one column** (in the project: one wrong weight or one hidden unit, because
  the probe runs over the hidden units). Then E·r = ±E_{:,j}, so ‖E·r‖ = ‖E‖_F for every ±1 vector: the signs
  cannot hide the error. A miss needs ‖ΔW_cpu·r‖² to exceed R² times its average ‖ΔW_cpu‖_F², and a concentration
  bound gives P ≤ exp(−((√(2R²−1) − 1)/2)²): about 1.2 × 10⁻⁴ for R = 5 and 1.0 × 10⁻⁶ for R = 6.
* **An error spread along one row** (rank 1 across all columns) is the slow case: one Rademacher sum can land near
  0, so a miss happens with probability about 0.8/R in simulation. Three vectors make it negligible.
* **Worst case (errors that cancel).** For a fixed nonzero E, E·r = 0 with probability at most 1/2 (Freivalds).
  With k independent vectors, at most 2⁻ᵏ (`probes:` in the API).
* **The probe is derived from the step number.** It is reproducible, not secret, so there is no guarantee against
  an adversary who knows it. The faults we target come from iOS stopping GPU work, not from an adversary.

Against our phone data: injected faults (reversed, halved, doubled, not finite, wrong span) 950 of 950 caught; on
real iOS stops, the projection check agreed with the full CPU recomputation in 1,050 of 1,050 cases; 0 false
alarms in 22,012 clean steps.

This is a summary. The full derivation and the simulation that produced these numbers are in the project notebook.
