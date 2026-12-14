# Baselines (record only)

The numbers of the baselines in the report are stored in `results/baselines/`. The code here is the code that produced
them. It is kept so the reader can see exactly what was run; it is **not runnable from this repository**.

- `global_roms/rom_baselines.py`, `rom_solve.py`: the regular (global) reduced-order models of the comparison table: an
  autoencoder NM-ROM and a CROM-style coordinate-network NM-ROM, each solved by least-squares Petrov-Galerkin projection,
  and POD with the same solve. Our own implementations, no hyper-reduction, trained on snapshots of the same 504 solved
  cases as the decoder. They import helper modules of the research repository of the study and ran on an NVIDIA A100.
  Results: `results/baselines/global_roms.json`.
- `basilisk/burgers2d.c`, `burgers.h`: the Burgers set-up for [Basilisk](http://basilisk.fr), an open-source
  adaptive-mesh code (second-order finite volumes, wavelet adaptation), run on one CPU core. Build:
  `qcc -O2 -disable-dimensions burgers2d.c -o burgers2d -lm`. Results: `results/baselines/basilisk.json`.
