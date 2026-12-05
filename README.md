# Wide Receiver Statistics Prediction Model

A small neural network that predicts an NFL wide receiver's **receiving yards in a single game**, used as a fixed workload to compare how hardware affects machine learning: the same network is trained and benchmarked on a **CPU, GPU and TPU**, then implemented in fixed-point **SystemVerilog** for an **FPGA** and analyzed in Xilinx Vivado.

Authors: Dylan Maokhamphiou-Douangpanya, Mario Andeola, Savneet Badial.

## What is in this repo

| Path | What it is |
|---|---|
| `CPU_WideREciever_Stats_Model_Juypter.ipynb` | Main model notebook: data prep, training, baselines, evaluation, confidence interval, and CPU benchmark |
| `CPU_Weights_&_ParlaySavant.ipynb` | Weight export for the FPGA (Q8.8 `.mem` files) and the ParlaySavant-style prop-line analysis |
| `TPU_Wide_Receiver_Stats_Model.ipynb` | TPU run (Google Colab) |
| `Tiger_Byte_GPU_WR_Stats_Model_Juypter.ipynb` | GPU run (University of the Pacific virtual GPU) |
| `SytemVerilog/` | FPGA design: `mlp.sv`, `mac.sv`, `relu.sv`, `testbench.sv`, trained weights in `Weights & Biases/`, and `Simulation Screenshots.pdf` |
| `wr_games_raw2.csv` | Current dataset (one row per receiver per game, 2010 to 2025) |
| `wr_games_raw.csv`, `processed_wr_stats.csv`, `load_data.py` | Earlier data files and the script that gathered data |

## Data

Game-level receiving data from [nflverse](https://nflreadr.nflverse.com/) and [Pro Football Reference](https://www.pro-football-reference.com/): 27,962 games from 366 receivers, 2010 to 2025. Receiving yards average 40.4 per game (median 31); about 20% of games reach the 70-yard "breakout" threshold.

**13 input features**, all known before kickoff: home or away; last-3-game targets, receptions, yards, touchdowns; last-8-game targets, receptions, yards, yards after catch; team pass attempts (last 3); opponent WR yards allowed (last 5) and pass-defense rank; career games played.

**Split by season** so the model is always tested on the future: train 2010 to 2023 (24,803 games), validate 2024 (1,697), test 2025 (1,462).

## Model

Fully connected MLP: 13 inputs, three ReLU hidden layers (128, 64, 32), one linear output. 12,161 parameters. Adam (lr 0.001), MSE loss, batch size 256, 30 epochs, seed 42, Keras.

## Results

**Accuracy on the held-out 2025 season** (mean absolute error, yards):

| Model | MAE |
|---|---|
| Training mean | 30.02 |
| Last-3-game average | 24.45 |
| Last-8-game average | 23.45 |
| Ridge regression | 23.12 |
| **MLP (128-64-32)** | **22.94** |

The MLP is best on game-level MAE, but only by about half a yard. It does not beat the last-8 baseline on season-total error or on breakout-game F1 (0.355 vs 0.448). The 80% prediction interval is well calibrated (80.0% coverage on 2025) but wide (about 68 yards).

**Platform benchmarks** (CPU is fastest for a model this small because overhead dominates arithmetic):

| Metric | CPU | GPU* | TPU* |
|---|---|---|---|
| Training throughput (samples/s) | 324,698 | 59,233 | 91,166 |
| Latency, 1 game (ms) | 1.0858 | 1.9506 | 3.4256 |
| Latency, full 2025 season (ms) | 1.5293 | 4.2081 | 4.7962 |

\*The GPU and TPU numbers come from earlier runs (a random split on the GPU; a larger 44,801-parameter network on the TPU). They are being rerun with the common notebooks so every platform uses identical settings.

**FPGA** (Q8.8 fixed point, implemented in Vivado):

| Resource | Used | Available |
|---|---|---|
| Slice LUTs | 3,294 | 41,000 (8.0%) |
| Slice registers | 3,696 | 82,000 (4.5%) |
| DSP slices | 1 | 240 (0.4%) |
| Bonded I/O | 229 | 300 (76%) |

- One prediction takes **11,936 clock cycles** (119.4 µs with a 10 ns clock). A single shared multiply-accumulate unit is reused across all four layers.
- Simulation output on a real 2025 game is **11528 (Q8.8) = 45.03 yards**, exactly matching a bit-accurate Python model of the same arithmetic. That model scores 22.91 yards MAE over all of 2025.
- Vivado's power estimate is 50.659 W with the junction temperature flagged as exceeded and confidence **Low**. Treat it as unrefined (default switching activity, not simulation-derived), not as a measurement. Timing closure at 100 MHz has not been confirmed.

## How to run

**Notebooks.** Put `wr_games_raw2.csv` next to the notebook (or in Google Drive for Colab) and run all cells. Install what is missing: `tensorflow`, `keras`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`. For the TPU, use a Colab TPU runtime.

**FPGA simulation (Vivado).**
1. Add `mlp.sv`, `mac.sv`, `relu.sv` as design sources and `testbench.sv` as the simulation top.
2. Add all eight `.mem` files (`w1` to `w4`, `b1` to `b4`) from `Weights & Biases/` as design sources. If the output stays 0, copy them into `<project>.sim/sim_1/behav/xsim/`.
3. Run Simulation, then in the Tcl console type `run all`. One prediction takes about 119.4 µs, so a fixed `run 1000ns` stops too early.
4. `done` pulses once and `predicted_yards_q8_8` reads **11528**. The console prints `PASS`.

## Limitations

- Single-game receiving yards are noisy, and the features leave out game script, injuries and coverage assignments.
- GPU and TPU benchmark rows are pending reruns (see above); no power was measured on the CPU, GPU or TPU, so energy per prediction cannot yet be compared.
- FPGA power and timing still need a constrained clock and simulation-derived switching activity.
- The ParlaySavant analysis is an internal prop-line simulation, not a head-to-head against ParlaySavant's published predictions.
- The proposal also listed receptions and touchdowns; only receiving yards (and the derived 70-yard breakout flag) are implemented.

## Data sources

- nflverse / `nflreadr`: https://nflreadr.nflverse.com/
- Pro Football Reference: https://www.pro-football-reference.com/
- hls4ml: https://fastmachinelearning.org/hls4ml/
