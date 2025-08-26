# Ising Model Monte Carlo Simulation

A high-performance Python CLI tool for simulating the 2D Ising model using Monte Carlo methods.

## Features

- **Monte Carlo Simulation**: Efficient Metropolis algorithm implementation
- **Temperature Scanning**: Study phase transitions across temperature ranges
- **Thermodynamic Observables**: Calculate energy, magnetization, heat capacity, and susceptibility
- **Visualization**: Generate spin configuration plots and thermodynamic property graphs
- **Critical Phenomena**: Built-in support for studying critical behavior near T_c ≈ 2.269
- **Flexible Parameters**: Configurable system size, coupling constants, and external fields
- **Data Export**: Save results in JSON format for further analysis

## Theoretical Background

The 2D Ising model is defined by the Hamiltonian:

```
H[{σ}] = -J ∑⟨i,j⟩ σᵢσⱼ - h ∑ᵢ σᵢ
```

Where:
- `J` is the coupling constant (J > 0 for ferromagnetic)
- `h` is the external magnetic field
- `σᵢ ∈ {-1, +1}` are spin variables on a square lattice

The simulation uses the Metropolis algorithm to sample configurations according to the Boltzmann distribution and calculate thermodynamic properties.

## Installation

### Prerequisites

- Python 3.12 or higher
- pip or uv package manager

### Install from Source

1. Clone the repository:
```bash
git clone <repository-url>
cd ising
```

2. Install the package:
```bash
# Using pip
pip install -e .

# Or using uv (recommended)
uv pip install -e .
```

### Dependencies

The package automatically installs the following dependencies:
- `numpy` (≥2.3.2) - Numerical computations
- `matplotlib` (≥3.10.5) - Plotting and visualization  
- `scipy` (≥1.16.1) - Statistical functions

## Usage

### Command Line Interface

After installation, you can use the `ising` command or run the module directly:

```bash
# Using installed command
ising --help

# Or run the module directly
python -m ising.main --help
```

### Basic Examples

#### Single Temperature Simulation

Run a simulation at a specific temperature:

```bash
# Basic simulation at T=2.5 with 32×32 lattice
ising --single --size 32 --temperature 2.5

# High precision simulation with more sweeps
ising --single --size 64 --temperature 2.269 --equilibration 5000 --production 20000

# Include visualization of spin configuration
ising --single --size 32 --temperature 1.5 --visualize

# With external magnetic field
ising --single --size 32 --temperature 2.0 --field 0.1 --visualize
```

#### Temperature Scan

Study phase transition by scanning across temperatures:

```bash
# Basic temperature scan
ising --scan --size 32 --temp-min 1.0 --temp-max 4.0 --num-temps 20 --plot

# High-resolution critical region study
ising --scan --size 64 --temp-min 2.0 --temp-max 2.5 --num-temps 50 --equilibration 3000

# Save results and plots
ising --scan --size 32 --temp-min 1.5 --temp-max 3.5 --num-temps 25 --output results.json --save-plots
```

### Command Line Arguments

#### Simulation Mode
- `--single`: Run single temperature simulation
- `--scan`: Run temperature scan (mutually exclusive)

#### System Parameters
- `--size L`: Linear system size (creates L×L lattice, default: 32)
- `--coupling J`: Coupling constant J (default: 1.0)
- `--field h`: External magnetic field (default: 0.0)

#### Single Temperature Parameters
- `--temperature T`: Temperature for single simulation (default: 2.5)

#### Temperature Scan Parameters
- `--temp-min T_MIN`: Minimum temperature (default: 1.0)
- `--temp-max T_MAX`: Maximum temperature (default: 4.0)
- `--num-temps N`: Number of temperature points (default: 16)

#### Simulation Parameters
- `--equilibration N`: Equilibration sweeps (default: 1000)
- `--production N`: Production sweeps for measurements (default: 5000)

#### Output Options
- `--output FILE`: Save results to JSON file
- `--plot`: Display plots of results
- `--save-plots`: Save plots to PNG files
- `--visualize`: Show spin configuration visualization

### Example Workflows

#### 1. Quick Phase Transition Study

```bash
# Study the ferromagnetic phase transition
ising --scan --size 32 --temp-min 1.5 --temp-max 3.5 --num-temps 20 --plot
```

#### 2. High-Precision Critical Point Analysis

```bash
# Focus on critical region with large system
ising --scan --size 128 --temp-min 2.1 --temp-max 2.4 --num-temps 30 \
      --equilibration 5000 --production 15000 --output critical_data.json
```

#### 3. External Field Effects

```bash
# Study magnetization under external field
ising --single --size 64 --temperature 2.5 --field 0.05 \
      --equilibration 2000 --production 10000 --visualize
```

#### 4. Low Temperature Ordered Phase

```bash
# Examine ordered ferromagnetic phase
ising --single --size 64 --temperature 1.0 --visualize --save-plots
```

### Output Data

#### Single Temperature Output
The simulation outputs key thermodynamic quantities:
- Energy per site
- Magnetization per site
- Absolute magnetization per site
- Heat capacity (C_V)
- Magnetic susceptibility (χ)
- Monte Carlo acceptance rate

#### Temperature Scan Output
Temperature scans produce arrays of observables versus temperature, suitable for:
- Phase transition identification
- Critical exponent analysis
- Finite-size scaling studies

#### Data Files
Results can be saved in JSON format containing:
- All measured observables
- Simulation parameters
- Statistical uncertainties
- Metadata (timestamps, system info)


### Theoretical Predictions

The 2D Ising model has known exact results:
- **Critical temperature**: T_c = 2/ln(1+√2) ≈ 2.269185 (in units k_B T/J)
- **Critical exponents**: β = 1/8, γ = 7/4, ν = 1, α = 0
- **Spontaneous magnetization**: m(T) ∝ (T_c - T)^β for T < T_c

## License

This project is licensed under the MIT License - see the LICENSE file for details.