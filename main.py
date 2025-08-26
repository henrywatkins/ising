#!/usr/bin/env python3
"""
Ising Model Monte Carlo Simulation CLI

A command-line interface for simulating the 2D Ising model using the Metropolis algorithm.
Implements the theoretical framework described in the outline.md file.
"""

import numpy as np
import matplotlib.pyplot as plt
import argparse
import sys
from pathlib import Path
from typing import Tuple, List, Dict, Any
import json


class IsingSimulation:
    """
    2D Ising Model Monte Carlo Simulation
    
    Implements the Metropolis algorithm for sampling spin configurations
    according to the Boltzmann distribution.
    """
    
    def __init__(self, size: int, J: float = 1.0, h: float = 0.0, T: float = 2.0):
        """
        Initialize the Ising model simulation.
        
        Args:
            size: Linear size of the square lattice (L x L)
            J: Coupling constant (positive for ferromagnetic)
            h: External magnetic field
            T: Temperature in units where k_B = 1
        """
        self.L = size
        self.N = size * size
        self.J = J
        self.h = h
        self.T = T
        self.beta = 1.0 / T if T > 0 else float('inf')
        
        # Initialize random spin configuration
        self.spins = np.random.choice([-1, 1], size=(size, size))
        
        # Pre-compute acceptance probabilities for efficiency
        self._precompute_probabilities()
        
        # Statistics tracking
        self.energy_history = []
        self.magnetization_history = []
        self.accepted_moves = 0
        self.total_moves = 0
    
    def _precompute_probabilities(self):
        """Pre-compute acceptance probabilities for different energy changes."""
        self.accept_prob = {}
        for dE in [-8, -4, 0, 4, 8]:  # Possible energy changes for 2D Ising
            if dE <= 0:
                self.accept_prob[dE] = 1.0
            else:
                self.accept_prob[dE] = np.exp(-self.beta * self.J * dE)
    
    def _periodic_boundary(self, i: int, j: int) -> Tuple[int, int]:
        """Apply periodic boundary conditions."""
        return i % self.L, j % self.L
    
    def _get_neighbors(self, i: int, j: int) -> List[Tuple[int, int]]:
        """Get the four nearest neighbors with periodic boundary conditions."""
        neighbors = [
            self._periodic_boundary(i + 1, j),
            self._periodic_boundary(i - 1, j), 
            self._periodic_boundary(i, j + 1),
            self._periodic_boundary(i, j - 1)
        ]
        return neighbors
    
    def _local_energy_change(self, i: int, j: int) -> float:
        """
        Calculate the energy change for flipping spin at position (i, j).
        
        Uses the efficient formula: ΔE = 2σᵢ(J∑ⱼσⱼ + h)
        """
        current_spin = self.spins[i, j]
        neighbors = self._get_neighbors(i, j)
        neighbor_sum = sum(self.spins[ni, nj] for ni, nj in neighbors)
        
        delta_E = 2 * current_spin * (self.J * neighbor_sum + self.h)
        return delta_E
    
    def _metropolis_step(self):
        """Perform one Metropolis Monte Carlo step."""
        # Randomly select a spin to flip
        i, j = np.random.randint(0, self.L, 2)
        
        # Calculate energy change
        delta_E = self._local_energy_change(i, j)
        
        # Accept or reject the move
        self.total_moves += 1
        if delta_E <= 0 or np.random.random() < self.accept_prob.get(int(delta_E/self.J), 0):
            self.spins[i, j] *= -1
            self.accepted_moves += 1
    
    def monte_carlo_sweep(self):
        """Perform one Monte Carlo sweep (N attempted spin flips)."""
        for _ in range(self.N):
            self._metropolis_step()
    
    def calculate_energy(self) -> float:
        """Calculate the total energy of the current configuration."""
        energy = 0.0
        
        # Interaction energy (count each pair once)
        for i in range(self.L):
            for j in range(self.L):
                # Only count right and down neighbors to avoid double counting
                right = (i, (j + 1) % self.L)
                down = ((i + 1) % self.L, j)
                
                energy -= self.J * self.spins[i, j] * self.spins[right]
                energy -= self.J * self.spins[i, j] * self.spins[down]
        
        # External field energy
        if self.h != 0:
            energy -= self.h * np.sum(self.spins)
        
        return energy
    
    def calculate_magnetization(self) -> float:
        """Calculate the total magnetization."""
        return np.sum(self.spins)
    
    def run_simulation(self, n_equilibration: int = 1000, n_production: int = 10000,
                      measurement_interval: int = 1) -> Dict[str, Any]:
        """
        Run the full Monte Carlo simulation.
        
        Args:
            n_equilibration: Number of sweeps for equilibration
            n_production: Number of sweeps for data collection
            measurement_interval: Measure observables every N sweeps
        
        Returns:
            Dictionary containing simulation results
        """
        print(f"Starting Ising simulation: L={self.L}, T={self.T:.3f}, J={self.J}, h={self.h}")
        
        # Equilibration phase
        print(f"Equilibration phase: {n_equilibration} sweeps...")
        for sweep in range(n_equilibration):
            self.monte_carlo_sweep()
            if (sweep + 1) % (n_equilibration // 10) == 0:
                progress = 100 * (sweep + 1) / n_equilibration
                print(f"  Equilibration progress: {progress:.1f}%")
        
        # Reset statistics after equilibration
        self.energy_history = []
        self.magnetization_history = []
        
        # Production phase
        print(f"Production phase: {n_production} sweeps...")
        for sweep in range(n_production):
            self.monte_carlo_sweep()
            
            if sweep % measurement_interval == 0:
                energy = self.calculate_energy()
                magnetization = self.calculate_magnetization()
                self.energy_history.append(energy)
                self.magnetization_history.append(magnetization)
            
            if (sweep + 1) % (n_production // 10) == 0:
                progress = 100 * (sweep + 1) / n_production
                print(f"  Production progress: {progress:.1f}%")
        
        # Calculate observables
        results = self._calculate_observables()
        
        # Add simulation parameters
        results['parameters'] = {
            'L': self.L,
            'N': self.N,
            'T': self.T,
            'J': self.J,
            'h': self.h,
            'n_equilibration': n_equilibration,
            'n_production': n_production,
            'acceptance_rate': self.accepted_moves / self.total_moves if self.total_moves > 0 else 0
        }
        
        return results
    
    def _calculate_observables(self) -> Dict[str, float]:
        """Calculate thermodynamic observables from collected data."""
        energies = np.array(self.energy_history)
        magnetizations = np.array(self.magnetization_history)
        
        # Basic quantities
        energy_per_site = energies / self.N
        magnetization_per_site = magnetizations / self.N
        abs_magnetization_per_site = np.abs(magnetization_per_site)
        
        # Averages
        avg_energy = np.mean(energy_per_site)
        avg_magnetization = np.mean(magnetization_per_site)
        avg_abs_magnetization = np.mean(abs_magnetization_per_site)
        
        # Fluctuations for response functions
        energy_variance = np.var(energies)
        magnetization_variance = np.var(magnetizations)
        abs_mag_variance = np.var(np.abs(magnetizations))
        
        # Heat capacity: C_V = β²/N * Var(H)
        heat_capacity = self.beta**2 * energy_variance / self.N
        
        # Magnetic susceptibility: χ = β * N * Var(m)
        susceptibility = self.beta * magnetization_variance / self.N
        
        # Susceptibility for |m|
        abs_susceptibility = self.beta * abs_mag_variance / self.N
        
        return {
            'energy_per_site': avg_energy,
            'magnetization_per_site': avg_magnetization,
            'abs_magnetization_per_site': avg_abs_magnetization,
            'heat_capacity': heat_capacity,
            'susceptibility': susceptibility,
            'abs_susceptibility': abs_susceptibility,
            'energy_variance': energy_variance / self.N**2,
            'magnetization_variance': magnetization_variance / self.N**2
        }


def temperature_scan(size: int, T_min: float, T_max: float, n_temps: int,
                    J: float = 1.0, h: float = 0.0, n_equilibration: int = 1000,
                    n_production: int = 5000, output_file: str = None) -> Dict[str, List]:
    """
    Perform a temperature scan of the Ising model.
    
    Args:
        size: System size (L x L)
        T_min: Minimum temperature
        T_max: Maximum temperature
        n_temps: Number of temperature points
        J: Coupling constant
        h: External field
        n_equilibration: Equilibration sweeps per temperature
        n_production: Production sweeps per temperature
        output_file: Optional file to save results
    
    Returns:
        Dictionary containing temperature-dependent observables
    """
    temperatures = np.linspace(T_min, T_max, n_temps)
    
    # Initialize result arrays
    results = {
        'temperatures': [],
        'energy_per_site': [],
        'magnetization_per_site': [],
        'abs_magnetization_per_site': [],
        'heat_capacity': [],
        'susceptibility': [],
        'abs_susceptibility': []
    }
    
    print(f"\nTemperature scan: {n_temps} points from T={T_min:.3f} to T={T_max:.3f}")
    print("="*60)
    
    for i, T in enumerate(temperatures):
        print(f"\nTemperature point {i+1}/{n_temps}: T = {T:.4f}")
        
        # Create and run simulation
        sim = IsingSimulation(size, J, h, T)
        sim_results = sim.run_simulation(n_equilibration, n_production)
        
        # Store results
        results['temperatures'].append(T)
        results['energy_per_site'].append(sim_results['energy_per_site'])
        results['magnetization_per_site'].append(sim_results['magnetization_per_site'])
        results['abs_magnetization_per_site'].append(sim_results['abs_magnetization_per_site'])
        results['heat_capacity'].append(sim_results['heat_capacity'])
        results['susceptibility'].append(sim_results['susceptibility'])
        results['abs_susceptibility'].append(sim_results['abs_susceptibility'])
        
        # Print current results
        print(f"  Results: E/N = {sim_results['energy_per_site']:.4f}, "
              f"|M|/N = {sim_results['abs_magnetization_per_site']:.4f}, "
              f"C_V = {sim_results['heat_capacity']:.4f}, "
              f"χ = {sim_results['susceptibility']:.4f}")
    
    # Save results if requested
    if output_file:
        save_results(results, output_file)
        print(f"\nResults saved to {output_file}")
    
    return results


def save_results(results: Dict, filename: str):
    """Save simulation results to JSON file."""
    # Convert numpy arrays to lists for JSON serialization
    json_results = {}
    for key, value in results.items():
        if isinstance(value, np.ndarray):
            json_results[key] = value.tolist()
        elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], np.float64):
            json_results[key] = [float(v) for v in value]
        else:
            json_results[key] = value
    
    with open(filename, 'w') as f:
        json.dump(json_results, f, indent=2)


def plot_results(results: Dict[str, List], save_plots: bool = False):
    """Create plots of temperature-dependent observables."""
    temperatures = results['temperatures']
    
    # Create figure with subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('2D Ising Model Monte Carlo Simulation Results', fontsize=16)
    
    # Energy per site
    ax1.plot(temperatures, results['energy_per_site'], 'bo-', markersize=4, linewidth=2)
    ax1.set_xlabel('Temperature (k_B T/J)')
    ax1.set_ylabel('Energy per site (E/N)')
    ax1.set_title('Internal Energy')
    ax1.grid(True, alpha=0.3)
    
    # Magnetization per site
    ax2.plot(temperatures, results['abs_magnetization_per_site'], 'ro-', markersize=4, linewidth=2, label='|M|/N')
    ax2.plot(temperatures, np.abs(results['magnetization_per_site']), 'r--', alpha=0.5, label='|⟨M⟩|/N')
    ax2.set_xlabel('Temperature (k_B T/J)')
    ax2.set_ylabel('Magnetization per site')
    ax2.set_title('Magnetization')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Heat capacity
    ax3.plot(temperatures, results['heat_capacity'], 'go-', markersize=4, linewidth=2)
    ax3.set_xlabel('Temperature (k_B T/J)')
    ax3.set_ylabel('Heat capacity (C_V)')
    ax3.set_title('Heat Capacity')
    ax3.grid(True, alpha=0.3)
    
    # Susceptibility
    ax4.plot(temperatures, results['abs_susceptibility'], 'mo-', markersize=4, linewidth=2)
    ax4.set_xlabel('Temperature (k_B T/J)')
    ax4.set_ylabel('Susceptibility (χ)')
    ax4.set_title('Magnetic Susceptibility')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_plots:
        plt.savefig('ising_results.png', dpi=300, bbox_inches='tight')
        print("Plots saved to ising_results.png")
    
    plt.show()


def visualize_configuration(sim: IsingSimulation, save_fig: bool = False):
    """Visualize the current spin configuration."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    
    # Create color map: +1 spins are white, -1 spins are black
    im = ax.imshow(sim.spins, cmap='RdBu', vmin=-1, vmax=1, interpolation='nearest')
    
    ax.set_title(f'Spin Configuration (L={sim.L}, T={sim.T:.3f})')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Spin value', rotation=270, labelpad=20)
    
    if save_fig:
        plt.savefig(f'spin_config_L{sim.L}_T{sim.T:.3f}.png', dpi=300, bbox_inches='tight')
        print(f"Configuration saved to spin_config_L{sim.L}_T{sim.T:.3f}.png")
    
    plt.show()


def estimate_critical_temperature():
    """
    Return the theoretical critical temperature for the 2D Ising model.
    
    From Onsager's exact solution: k_B T_c / J = 2 / ln(1 + √2) ≈ 2.269
    """
    return 2.0 / np.log(1 + np.sqrt(2))


def main():
    """Main CLI interface for the Ising model simulation."""
    parser = argparse.ArgumentParser(
        description="2D Ising Model Monte Carlo Simulation CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single temperature simulation
  python main.py --single --size 32 --temperature 2.5 --equilibration 2000 --production 10000

  # Temperature scan around critical point  
  python main.py --scan --size 64 --temp-min 1.5 --temp-max 3.5 --num-temps 20

  # Critical region study
  python main.py --scan --size 128 --temp-min 2.0 --temp-max 2.5 --num-temps 50 --equilibration 5000

  # With external field
  python main.py --single --size 32 --temperature 2.0 --field 0.1 --visualize
        """
    )
    
    # Simulation mode
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument('--single', action='store_true', 
                           help='Run single temperature simulation')
    mode_group.add_argument('--scan', action='store_true',
                           help='Run temperature scan')
    
    # System parameters
    parser.add_argument('--size', type=int, default=32,
                       help='Linear system size L (creates L×L lattice, default: 32)')
    parser.add_argument('--coupling', type=float, default=1.0,
                       help='Coupling constant J (default: 1.0)')
    parser.add_argument('--field', type=float, default=0.0,
                       help='External magnetic field h (default: 0.0)')
    
    # Single temperature parameters
    parser.add_argument('--temperature', type=float, default=2.5,
                       help='Temperature for single simulation (default: 2.5)')
    
    # Temperature scan parameters
    parser.add_argument('--temp-min', type=float, default=1.0,
                       help='Minimum temperature for scan (default: 1.0)')
    parser.add_argument('--temp-max', type=float, default=4.0,
                       help='Maximum temperature for scan (default: 4.0)')
    parser.add_argument('--num-temps', type=int, default=16,
                       help='Number of temperature points (default: 16)')
    
    # Simulation parameters
    parser.add_argument('--equilibration', type=int, default=1000,
                       help='Number of equilibration sweeps (default: 1000)')
    parser.add_argument('--production', type=int, default=5000,
                       help='Number of production sweeps (default: 5000)')
    
    # Output options
    parser.add_argument('--output', type=str,
                       help='Output file for results (JSON format)')
    parser.add_argument('--plot', action='store_true',
                       help='Show plots of results')
    parser.add_argument('--save-plots', action='store_true',
                       help='Save plots to files')
    parser.add_argument('--visualize', action='store_true',
                       help='Visualize spin configuration')
    
    # Parse arguments
    args = parser.parse_args()
    
    # Print theoretical critical temperature
    T_c = estimate_critical_temperature()
    print(f"2D Ising Model Monte Carlo Simulation")
    print(f"Theoretical critical temperature: T_c = {T_c:.6f} (k_B T/J)")
    print("="*60)
    
    if args.single:
        # Single temperature simulation
        print(f"Single temperature simulation")
        sim = IsingSimulation(args.size, args.coupling, args.field, args.temperature)
        results = sim.run_simulation(args.equilibration, args.production)
        
        # Print results
        print(f"\nSimulation Results:")
        print(f"  Energy per site:          {results['energy_per_site']:.6f}")
        print(f"  Magnetization per site:   {results['magnetization_per_site']:.6f}")
        print(f"  |Magnetization| per site: {results['abs_magnetization_per_site']:.6f}")
        print(f"  Heat capacity:            {results['heat_capacity']:.6f}")
        print(f"  Susceptibility:           {results['susceptibility']:.6f}")
        print(f"  Acceptance rate:          {results['parameters']['acceptance_rate']:.3f}")
        
        # Save results
        if args.output:
            save_results(results, args.output)
            print(f"  Results saved to {args.output}")
        
        # Visualize configuration
        if args.visualize:
            visualize_configuration(sim, args.save_plots)
    
    elif args.scan:
        # Temperature scan
        results = temperature_scan(
            args.size, args.temp_min, args.temp_max, args.num_temps,
            args.coupling, args.field, args.equilibration, args.production,
            args.output
        )
        
        # Show/save plots
        if args.plot or args.save_plots:
            plot_results(results, args.save_plots)
    
    print("\nSimulation completed successfully!")


if __name__ == "__main__":
    main()
