import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

def compute_accelerations(positions, masses, G=1.0, epsilon=1e-3):
    N = len(positions)
    accelerations = np.zeros_like(positions)

    for i in range(N):
        for j in range(N):
            if i == j:
                continue
        
            diff = positions[j]-positions[i]
            dist_sq = np.dot(diff,diff) + epsilon**2
            inv_dist_cube = 1.0 / (dist_sq * np.sqrt(dist_sq))
            accelerations[i] += G * masses[j] * diff * inv_dist_cube

    return accelerations

#euler's method? but it's basically simple kin

def step(positions, velocities, masses, dt, G=1.0, epsilon=1e-2):
    accelerations_old = compute_accelerations(positions, masses, G,epsilon)
    positions += velocities * dt + (0.5 * (accelerations_old) * dt**2)
    accelerations_new = compute_accelerations(positions, masses, G,epsilon)

    velocities += 0.5 * (accelerations_new+accelerations_old) * dt

    return positions, velocities

def compute_energy(positions, velocities, masses, G=1.0):
    N = len(positions)

    # --- KINETIC ENERGY ---
    kinetic = 0.0
    for i in range(N):
        kinetic += 0.5 * masses[i] * np.dot(velocities[i], velocities[i])

    # --- POTENTIAL ENERGY ---
    potential = 0.0
    for i in range(N):
        for j in range(i + 1, N):  # avoid double counting
            diff = positions[j] - positions[i]
            r = np.linalg.norm(diff)
            potential -= G * masses[i] * masses[j] / r

    return kinetic + potential


def simulate(positions, velocities, masses, dt, steps):
    trajectory= []
    energies = []

    for _ in range(steps):
        positions, velocities = step(positions, velocities, masses, dt)
        trajectory.append(positions.copy())
        energies.append(compute_energy(positions, velocities, masses))

    

    return np.array(trajectory), np.array(energies)

def animate_simulation(traj):

    fig, ax = plt.subplots(figsize=(6, 6))  # fixed figure size
    ax.set_aspect('equal')

    # --- FIXED LIMITS ---
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)

    particles, = ax.plot([], [], 'o')

    def update(frame):
        x = traj[frame, :, 0]
        y = traj[frame, :, 1]
        particles.set_data(x, y)
        return particles,

    anim = FuncAnimation(fig, update, frames=len(traj), interval=20)
    plt.show()


positions = np.array([
    [ 1.0,  0.0],
    [-0.5,  np.sqrt(3)/2],
    [-0.5, -np.sqrt(3)/2]
])

v = 1 / np.sqrt(3)

velocities = np.array([
    [ 0.0,  v],
    [-np.sqrt(3)/2 * v, -0.5 * v],
    [ np.sqrt(3)/2 * v, -0.5 * v]
])

masses = np.array([1.0, 1.0, 1.0])

dt = 0.05
steps = 5000

traj,ener = simulate(positions, velocities, masses, dt, steps)

print(traj)

animate_simulation(traj)

# plt.figure()
# for i in range(len(masses)):
#     plt.plot(traj[:,i,0], traj[:, i, 1])

# plt.xlabel("x")
# plt.ylabel("y")
# plt.title("Particle Trajectories")
# plt.axis("equal")
# plt.show()
