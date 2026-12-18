# Analysis and Verification of Mobile and Cyber-Physical Extensions to Sequence Diagrams in the Hybrid $\pi$-Calculus
This project implements a tool for automatically translating Extended Sequence Diagrams (ESD) into Hybrid $\pi$-Calculus (HpC) processes, enabling modeling, simulation, and analysis. The tool supports formal modeling of complex discrete-continuous hybrid systems, process standardization, automated simulation, and trajectory visualization. 

## File Structure

| File | Description |
|------|-------------|
| `README.md` | Project documentation |
| `esd.py` | Core module for ESD parsing and HpC process generation |
| `hpc.py` | Syntax structure definition for Hybrid $\pi$-Calculus |
| `expr.py` | Expression evaluation module supporting variables, constants, binary operations (e.g., `+`, `-`, `*`, `/`), and unary operations (e.g., `¬` for logical negation) |
| `standardize_process.py` | Standardization of HpC processes and variable conflict resolution |
| `simulator.py` | Discrete-continuous hybrid simulation engine |
| `sim_test.py` | Batch automation testing script for multiple cases |
| `simulatorplot.py` | Automated trajectory plotting and statistical analysis |
| `example/` | Directory for batch case inputs and outputs |
| `FAC/` | Run the handover failure and external disturbance scenarios, and draw the figure; the six simulations are executed automatically if the trajectory CSVs or summary are missing, empty, or older than the relevant inputs or source files. |

## Usage

1. Prepare the input file `example.txt` following the specified sequence diagram format.
2. Run the main script `esd.py`:
   ```bash
   python esd.py
   ```
3. View the translation results:
   - Console output
   - The generated `example_translated_output.txt` file (HpC process with syntactic sugar)
   - The generated `example_standardized_output.txt` file (standardized HpC processes)
4. Run the simulation script `simulator.py`:
   ```bash
   python simulator.py
   ```
   This generates the following simulation outputs:
   - `example_simulation_events.txt` – Simulation event log
   - `example_steps.txt` – Reduction step log
   - `example_trace.txt` – Continuous evolution trajectory file
5. Visualize the trajectories. 
![alt text](image.png)
6. Run batch tests. Execute the batch testing script `sim_test.py`:
   ```bash
   python sim_test.py
   ```
   This automatically processes multiple case files in the `example/` directory.
7. Run the handover failure and external disturbance scenarios
   ```bash
   python FAC/run_cases.py
   python FAC/plot.py
   ```
![alt text](FAC\figures\handover.png)

## Development Environment

Python 3.9.18

typing_extensions 4.12.2

scipy 1.13.1

pandas 2.2.3

matplotlib 3.9.4.
