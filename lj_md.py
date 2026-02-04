"""
2D Lennard-Jones MD Code with Thermostat & Barostat
Learn MD fundamentals and compare with LAMMPS implementation
"""

import numpy as np
import matplotlib.pyplot as plt

class LennardJonesMD:
    """
    Complete 2D MD simulator with NVE, NVT, and NPT ensembles
    
    This implements the SAME algorithms as LAMMPS!
    Compare this code with LAMMPS source:
    - NVE: LAMMPS src/fix_nve.cpp
    - NVT: LAMMPS src/fix_nvt.cpp (Nose-Hoover)
    - NPT: LAMMPS src/fix_npt.cpp
    """
    
    def __init__(self, n_atoms=64, box_size=10.0, dt=0.005, temperature=1.0):
        """
        Initialize simulation
        
        Parameters match LAMMPS units (LJ reduced units):
        - Energy: epsilon
        - Distance: sigma  
        - Mass: m
        - Time: sigma * sqrt(m/epsilon)
        """
        self.n_atoms = n_atoms
        self.box_size = box_size
        self.dt = dt
        self.target_temp = temperature
        
        # Particle data
        self.positions = self._initialize_positions()
        self.velocities = self._initialize_velocities(temperature)
        self.forces = np.zeros((n_atoms, 2))
        self.mass = np.ones(n_atoms)  # All atoms have mass = 1
        
        # For NPT: box can change size
        self.initial_box_size = box_size
        
        # Thermostat variables (Nose-Hoover)
        self.thermostat_mass = 100.0 * self.n_atoms  # Q in equations
        self.thermostat_velocity = 0.0               # eta_dot (xi in LAMMPS)
        self.thermostat_position = 0.0               # eta (not used in velocity form)
        
        # Barostat variables (Nose-Hoover for pressure)
        self.target_pressure = 1.0
        self.barostat_mass = 1000.0
        self.barostat_velocity = 0.0  # Box velocity
        
        # Tracking
        self.time_steps = []
        self.energies = {'KE': [], 'PE': [], 'TE': []}
        self.temperatures = []
        self.pressures = []
        self.box_sizes = []
        
    def _initialize_positions(self):
        """Place atoms on square grid - same as LAMMPS lattice command"""
        n_per_side = int(np.ceil(np.sqrt(self.n_atoms)))
        spacing = self.box_size / n_per_side
        
        positions = []
        for i in range(n_per_side):
            for j in range(n_per_side):
                if len(positions) < self.n_atoms:
                    x = (i + 0.5) * spacing
                    y = (j + 0.5) * spacing
                    positions.append([x, y])
        
        return np.array(positions)
    
    def _initialize_velocities(self, temperature):
        """
        Maxwell-Boltzmann distribution
        LAMMPS equivalent: velocity create command
        """
        velocities = np.random.randn(self.n_atoms, 2)
        velocities *= np.sqrt(temperature)  # Scale to temperature
        velocities -= np.mean(velocities, axis=0)  # Remove COM motion
        return velocities
    
    def _apply_periodic_boundary(self, r):
        """
        Minimum image convention
        LAMMPS: src/domain.cpp - Domain::minimum_image()
        """
        return r - self.box_size * np.round(r / self.box_size)
    
    def compute_forces_and_energy(self):
        """
        Lennard-Jones force calculation
        
        COMPARE WITH: LAMMPS src/pair_lj_cut.cpp - PairLJCut::compute()
        
        LJ potential: U(r) = 4*epsilon*[(sigma/r)^12 - (sigma/r)^6]
        LJ force: F(r) = 24*epsilon*[2*(sigma/r)^13 - (sigma/r)^7] * r_vec/r
        
        With epsilon=1, sigma=1 (reduced units):
        U(r) = 4*[(1/r)^12 - (1/r)^6]
        F(r) = 24*[2*(1/r)^13 - (1/r)^7] * r_vec/r
        """
        self.forces = np.zeros((self.n_atoms, 2))
        potential_energy = 0.0
        virial = 0.0  # For pressure calculation
        
        # Cutoff distance (same as LAMMPS default for lj/cut)
        r_cut = 2.5  # Standard cutoff at 2.5*sigma
        
        for i in range(self.n_atoms):
            for j in range(i + 1, self.n_atoms):
                # Separation vector
                r_ij = self.positions[j] - self.positions[i]
                
                # Minimum image (periodic boundaries)
                r_ij = self._apply_periodic_boundary(r_ij)
                
                # Distance
                r2 = np.dot(r_ij, r_ij)  # r squared
                r = np.sqrt(r2)
                
                # Skip if beyond cutoff or too close
                if r > r_cut or r < 0.1:
                    continue
                
                # LJ calculation (same math as LAMMPS!)
                r2inv = 1.0 / r2
                r6inv = r2inv * r2inv * r2inv
                
                # Force magnitude: 24*[2*r^(-13) - r^(-7)] / r
                # Simplified: 24 * r^(-2) * [2*r^(-12) - r^(-6)]
                force_mag = 24.0 * r2inv * r6inv * (2.0 * r6inv - 1.0)
                
                # Force vector
                force_vec = force_mag * r_ij
                
                # Newton's 3rd law
                self.forces[i] += force_vec
                self.forces[j] -= force_vec
                
                # Potential energy: 4*[r^(-12) - r^(-6)]
                potential_energy += 4.0 * r6inv * (r6inv - 1.0)
                
                # Virial for pressure: sum of r*F
                # In 2D: virial = sum(r_ij * F_ij)
                virial += np.dot(r_ij, force_vec)
        
        self.virial = virial
        return potential_energy
    
    def calculate_kinetic_energy(self):
        """KE = (1/2) * m * v^2"""
        return 0.5 * np.sum(self.mass[:, np.newaxis] * self.velocities**2)
    
    def calculate_temperature(self):
        """
        Temperature from kinetic energy
        LAMMPS: src/compute_temp.cpp
        
        In 2D: T = KE / (N * k_B)
        With k_B = 1: T = KE / N
        """
        ke = self.calculate_kinetic_energy()
        # 2D: 2 degrees of freedom per particle
        return ke / self.n_atoms
    
    def calculate_pressure(self):
        """
        Pressure from virial theorem
        LAMMPS: src/compute_pressure.cpp
        
        In 2D: P = (N*k_B*T + Virial) / Area
        With k_B = 1: P = (N*T + Virial) / Area
        
        Virial = -sum(r_ij * F_ij) over all pairs
        """
        temp = self.calculate_temperature()
        area = self.box_size * self.box_size
        
        # Ideal gas term + virial correction
        pressure = (self.n_atoms * temp + self.virial) / area
        return pressure
    
    # ========================================================================
    # INTEGRATION SCHEMES - Compare with LAMMPS!
    # ========================================================================
    
    def velocity_verlet_nve(self):
        """
        NVE ensemble: Energy conserving (microcanonical)
        COMPARE WITH: LAMMPS src/fix_nve.cpp - FixNVE::initial_integrate()
                                              - FixNVE::final_integrate()
        
        Algorithm:
        1. v(t+dt/2) = v(t) + (F(t)/m) * dt/2
        2. r(t+dt) = r(t) + v(t+dt/2) * dt
        3. Compute F(t+dt) at new positions
        4. v(t+dt) = v(t+dt/2) + (F(t+dt)/m) * dt/2
        """
        # Step 1: Half-step velocity update
        self.velocities += 0.5 * self.forces / self.mass[:, np.newaxis] * self.dt
        
        # Step 2: Full-step position update
        self.positions += self.velocities * self.dt
        self.positions = self._apply_periodic_boundary(self.positions)
        
        # Step 3: Compute new forces
        pe = self.compute_forces_and_energy()
        
        # Step 4: Complete velocity update
        self.velocities += 0.5 * self.forces / self.mass[:, np.newaxis] * self.dt
        
        return pe
    
    def velocity_verlet_nvt_nose_hoover(self):
        """
        NVT ensemble: Nose-Hoover thermostat (constant temperature)
        COMPARE WITH: LAMMPS src/fix_nvt.cpp - FixNVT::nve_v() and nve_x()
        
        This is THE standard thermostat in LAMMPS (fix nvt)
        
        Nose-Hoover equations:
        dv/dt = F/m - xi*v      (xi is friction coefficient)
        dr/dt = v
        dxi/dt = (T_current - T_target) / Q
        
        Where Q is "thermostat mass" controlling coupling strength
        
        WHY NOSE-HOOVER?
        - Generates canonical (NVT) ensemble correctly
        - Deterministic (reproducible)
        - Better than simple velocity rescaling
        """
        # Calculate current temperature
        T_current = self.calculate_temperature()
        
        # Update thermostat velocity (friction coefficient)
        # dxi/dt = (T_current - T_target) / Q
        dxi_dt = (T_current - self.target_temp) / self.thermostat_mass
        
        # Half-step thermostat update
        self.thermostat_velocity += 0.5 * dxi_dt * self.dt
        
        # Velocity update with thermostat friction
        # dv/dt = F/m - xi*v
        friction = np.exp(-self.thermostat_velocity * self.dt)
        
        # Step 1: Half-step velocity with friction
        self.velocities *= friction
        self.velocities += 0.5 * self.forces / self.mass[:, np.newaxis] * self.dt
        
        # Step 2: Position update
        self.positions += self.velocities * self.dt
        self.positions = self._apply_periodic_boundary(self.positions)
        
        # Step 3: Force calculation
        pe = self.compute_forces_and_energy()
        
        # Step 4: Complete velocity update
        self.velocities += 0.5 * self.forces / self.mass[:, np.newaxis] * self.dt
        self.velocities *= friction
        
        # Update thermostat again (second half-step)
        T_current = self.calculate_temperature()
        dxi_dt = (T_current - self.target_temp) / self.thermostat_mass
        self.thermostat_velocity += 0.5 * dxi_dt * self.dt
        
        return pe
    
    def velocity_verlet_npt_nose_hoover(self):
        """
        NPT ensemble: Nose-Hoover barostat + thermostat
        COMPARE WITH: LAMMPS src/fix_npt.cpp
        
        Now BOTH temperature AND pressure are controlled
        Box size can change to maintain pressure!
        
        Additional equations:
        dL/dt = v_box * L       (L is box length)
        dv_box/dt = (P_current - P_target) / W
        
        Where W is "barostat mass" (like Q for thermostat)
        """
        # Get current thermodynamic properties
        T_current = self.calculate_temperature()
        P_current = self.calculate_pressure()
        
        # Update thermostat
        dxi_dt = (T_current - self.target_temp) / self.thermostat_mass
        self.thermostat_velocity += 0.5 * dxi_dt * self.dt
        
        # Update barostat (pressure coupling)
        # dv_box/dt = (P_current - P_target) / W
        dv_box_dt = (P_current - self.target_pressure) / self.barostat_mass
        self.barostat_velocity += 0.5 * dv_box_dt * self.dt
        
        # Box scaling factor
        box_factor = np.exp(self.barostat_velocity * self.dt)
        
        # Scale box and positions
        self.box_size *= box_factor
        self.positions *= box_factor
        
        # Velocity update (with both thermostat and barostat effects)
        friction = np.exp(-(self.thermostat_velocity + self.barostat_velocity) * self.dt)
        
        self.velocities *= friction
        self.velocities += 0.5 * self.forces / self.mass[:, np.newaxis] * self.dt
        
        # Position update
        self.positions += self.velocities * self.dt
        self.positions = self._apply_periodic_boundary(self.positions)
        
        # Force calculation
        pe = self.compute_forces_and_energy()
        
        # Complete updates
        self.velocities += 0.5 * self.forces / self.mass[:, np.newaxis] * self.dt
        self.velocities *= friction
        
        # Update thermostat and barostat (second half)
        T_current = self.calculate_temperature()
        P_current = self.calculate_pressure()
        
        dxi_dt = (T_current - self.target_temp) / self.thermostat_mass
        self.thermostat_velocity += 0.5 * dxi_dt * self.dt
        
        dv_box_dt = (P_current - self.target_pressure) / self.barostat_mass
        self.barostat_velocity += 0.5 * dv_box_dt * self.dt
        
        return pe
    
    # ========================================================================
    # RUN SIMULATION
    # ========================================================================
    
    def run(self, n_steps=10000, ensemble='NVE', output_freq=100):
        """
        Run MD simulation
        
        Parameters:
        -----------
        n_steps : int
            Number of timesteps
        ensemble : str
            'NVE' (energy conserving)
            'NVT' (constant temperature - Nose-Hoover thermostat)
            'NPT' (constant pressure and temperature)
        output_freq : int
            How often to save/print data
        """
        print(f"{'='*60}")
        print(f"Starting {ensemble} simulation")
        print(f"Atoms: {self.n_atoms}, Box: {self.box_size:.2f}")
        print(f"Target T: {self.target_temp:.2f}, Timestep: {self.dt}")
        if ensemble == 'NPT':
            print(f"Target P: {self.target_pressure:.2f}")
        print(f"{'='*60}")
        
        # Initial force calculation
        pe = self.compute_forces_and_energy()
        
        for step in range(n_steps):
            # Choose integration method
            if ensemble == 'NVE':
                pe = self.velocity_verlet_nve()
            elif ensemble == 'NVT':
                pe = self.velocity_verlet_nvt_nose_hoover()
            elif ensemble == 'NPT':
                pe = self.velocity_verlet_npt_nose_hoover()
            else:
                raise ValueError(f"Unknown ensemble: {ensemble}")
            
            # Calculate properties
            ke = self.calculate_kinetic_energy()
            te = pe + ke
            temp = self.calculate_temperature()
            press = self.calculate_pressure()
            
            # Store data
            if step % output_freq == 0:
                self.time_steps.append(step * self.dt)
                self.energies['KE'].append(ke)
                self.energies['PE'].append(pe)
                self.energies['TE'].append(te)
                self.temperatures.append(temp)
                self.pressures.append(press)
                self.box_sizes.append(self.box_size)
                
                print(f"Step {step:6d} | T={temp:.3f} | P={press:.3f} | "
                      f"Box={self.box_size:.3f} | KE={ke:.2f} | PE={pe:.2f}")
        
        print(f"{'='*60}")
        print(f"Simulation complete!")
        print(f"Final T: {temp:.3f} (target: {self.target_temp:.3f})")
        if ensemble == 'NPT':
            print(f"Final P: {press:.3f} (target: {self.target_pressure:.3f})")
            print(f"Final box: {self.box_size:.3f} (initial: {self.initial_box_size:.3f})")
    
    def plot_results(self, ensemble='NVE'):
        """Visualize results and compare with expected behavior"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        t = self.time_steps
        
        # Energy plot
        ax = axes[0, 0]
        ax.plot(t, self.energies['KE'], label='Kinetic', alpha=0.7)
        ax.plot(t, self.energies['PE'], label='Potential', alpha=0.7)
        ax.plot(t, self.energies['TE'], label='Total', linewidth=2, color='black')
        ax.set_xlabel('Time')
        ax.set_ylabel('Energy')
        if ensemble == 'NVE':
            ax.set_title('NVE: Total Energy MUST be flat!')
        else:
            ax.set_title('Energy Evolution')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Temperature
        ax = axes[0, 1]
        ax.plot(t, self.temperatures, color='red', alpha=0.7)
        ax.axhline(y=self.target_temp, color='black', linestyle='--', 
                   label=f'Target: {self.target_temp}')
        ax.set_xlabel('Time')
        ax.set_ylabel('Temperature')
        if ensemble == 'NVT' or ensemble == 'NPT':
            ax.set_title('NVT/NPT: Temperature should oscillate around target')
        else:
            ax.set_title('NVE: Temperature fluctuates naturally')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Pressure
        ax = axes[0, 2]
        ax.plot(t, self.pressures, color='blue', alpha=0.7)
        if ensemble == 'NPT':
            ax.axhline(y=self.target_pressure, color='black', linestyle='--',
                      label=f'Target: {self.target_pressure}')
        ax.set_xlabel('Time')
        ax.set_ylabel('Pressure')
        ax.set_title('Pressure Evolution')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Energy drift (NVE check)
        ax = axes[1, 0]
        if len(self.energies['TE']) > 0:
            drift = np.array(self.energies['TE']) - self.energies['TE'][0]
            ax.plot(t, drift, color='black')
            ax.axhline(y=0, color='r', linestyle='--', alpha=0.5)
            ax.set_xlabel('Time')
            ax.set_ylabel('Energy Drift')
            ax.set_title('Total Energy Drift (should be ~0 for NVE)')
            ax.grid(True, alpha=0.3)
        
        # Box size (for NPT)
        ax = axes[1, 1]
        ax.plot(t, self.box_sizes, color='green', alpha=0.7)
        ax.axhline(y=self.initial_box_size, color='black', linestyle='--',
                  label='Initial')
        ax.set_xlabel('Time')
        ax.set_ylabel('Box Size')
        if ensemble == 'NPT':
            ax.set_title('NPT: Box adjusts to maintain pressure')
        else:
            ax.set_title('Box Size (constant in NVE/NVT)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Final configuration
        ax = axes[1, 2]
        ax.scatter(self.positions[:, 0], self.positions[:, 1], s=100, alpha=0.6)
        ax.set_xlim(0, self.box_size)
        ax.set_ylim(0, self.box_size)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_title('Final Configuration')
        ax.set_aspect('equal')
        
        plt.tight_layout()
        plt.show()


# ===========================================================================
# USAGE EXAMPLES - Try each ensemble!
# ===========================================================================

if __name__ == "__main__":
    
    print("\n" + "="*70)
    print("EXAMPLE 1: NVE Ensemble (Energy Conservation)")
    print("="*70)
    sim_nve = LennardJonesMD(n_atoms=64, box_size=10.0, dt=0.005, temperature=1.0)
    sim_nve.run(n_steps=5000, ensemble='NVE', output_freq=500)
    sim_nve.plot_results(ensemble='NVE')
    
    print("\n" + "="*70)
    print("EXAMPLE 2: NVT Ensemble (Nose-Hoover Thermostat)")
    print("="*70)
    sim_nvt = LennardJonesMD(n_atoms=64, box_size=10.0, dt=0.005, temperature=1.5)
    sim_nvt.target_temp = 1.5  # Heat the system!
    sim_nvt.run(n_steps=5000, ensemble='NVT', output_freq=500)
    sim_nvt.plot_results(ensemble='NVT')
    
    print("\n" + "="*70)
    print("EXAMPLE 3: NPT Ensemble (Barostat + Thermostat)")
    print("="*70)
    sim_npt = LennardJonesMD(n_atoms=64, box_size=10.0, dt=0.005, temperature=1.0)
    sim_npt.target_pressure = 0.5  # Low pressure -> box expands!
    sim_npt.run(n_steps=5000, ensemble='NPT', output_freq=500)
    sim_npt.plot_results(ensemble='NPT')


"""
===========================================================================
EXERCISES TO UNDERSTAND THERMOSTATS/BAROSTATS
===========================================================================

EXERCISE 1: Energy Conservation in NVE
- Run NVE with dt=0.005 (stable)
- Run NVE with dt=0.02 (unstable - watch energy explode!)
- Why? Integration error accumulates when timestep too large

EXERCISE 2: Thermostat Coupling Strength
- Change thermostat_mass from 100 to 10 (strong coupling)
- Change thermostat_mass to 1000 (weak coupling)
- Strong coupling = faster temperature control but less physical
- Weak coupling = slower control but more realistic fluctuations

EXERCISE 3: Compare Ensembles
- Run same system with NVE, NVT, NPT
- Compare temperature fluctuations
- NVE: large fluctuations
- NVT: controlled around target
- NPT: controlled + box changes

EXERCISE 4: Pressure Control
- In NPT, set target_pressure = 0.1 (very low)
- Watch box expand!
- Set target_pressure = 5.0 (very high)  
- Watch box compress!

EXERCISE 5: Match LAMMPS
- Run this Python code with specific parameters
- Create equivalent LAMMPS input:
  
  units lj
  atom_style atomic
  lattice sq 0.64
  region box block 0 10 0 10 -0.5 0.5
  create_box 1 box
  create_atoms 1 box
  mass 1 1.0
  pair_style lj/cut 2.5
  pair_coeff * * 1.0 1.0 2.5
  timestep 0.005
  fix 1 all nvt temp 1.0 1.0 0.5
  run 5000
  
- Compare temperature evolution - should be similar!

===========================================================================
COMPARING WITH LAMMPS SOURCE CODE
===========================================================================

Open LAMMPS source and compare side-by-side:

1. Force Calculation:
   Python: compute_forces_and_energy()
   LAMMPS: src/pair_lj_cut.cpp - PairLJCut::compute()
   
   Look for: r2inv, r6inv, forcelj calculations
   SAME MATH!

2. NVE Integration:
   Python: velocity_verlet_nve()
   LAMMPS: src/fix_nve.cpp - FixNVE::initial_integrate(), final_integrate()
   
   Look for: v += f/m * dt, x += v * dt
   SAME ALGORITHM!

3. Nose-Hoover Thermostat:
   Python: velocity_verlet_nvt_nose_hoover()
   LAMMPS: src/fix_nvt.cpp - FixNH::nve_v(), nve_x()
   
   Look for: eta (our xi), factor_eta, dtv/dtf
   SAME PHYSICS!

4. Barostat:
   Python: velocity_verlet_npt_nose_hoover()
   LAMMPS: src/fix_npt.cpp
   
   Look for: epsilon (box strain), p_current, p_target
   SAME CONCEPT!

KEY INSIGHT:
This Python code IS a simplified LAMMPS! The algorithms are identical.
LAMMPS just adds:
- 3D instead of 2D
- Multiple atom types
- More potential types
- Parallel computing
- Better neighbor lists

But the CORE physics is the same!
"""
