import pennylane as qml
from pennylane import numpy as np
import matplotlib.pyplot as plt

# Device setup
dev = qml.device("default.qubit", wires=1)

# Hamiltonian for a given 2x2 matrix problem
def build_hamiltonian(A, b):
    # Mapping Ax=b to Pauli decomposition for 1-qubit system
    # H = c0*I + c1*X + c2*Z
    c0 = 0.5 * (A[0,0] + A[1,1])
    c1 = 0.5 * (A[0,1] + A[1,0])
    c2 = 0.5 * (A[0,0] - A[1,1])
    return c0 * qml.Identity(0) + c1 * qml.PauliX(0) + c2 * qml.PauliZ(0)

# --- QUANTUM ANSÄTZE (CIRCUITS) ---
@qml.qnode(dev)
def circuit_ry(w, H):
    qml.RY(w[0], wires=0)
    return qml.expval(H)

@qml.qnode(dev)
def state_ry(w):
    qml.RY(w[0], wires=0)
    return qml.state()

@qml.qnode(dev)
def circuit_rot(w, H):
    qml.Rot(w[0], w[1], w[2], wires=0)
    return qml.expval(H)

@qml.qnode(dev)
def state_rot(w):
    qml.Rot(w[0], w[1], w[2], wires=0)
    return qml.state()

@qml.qnode(dev)
def circuit_rx_rz(w, H):
    qml.RX(w[0], wires=0)
    qml.RZ(w[1], wires=0)
    return qml.expval(H)

@qml.qnode(dev)
def state_rx_rz(w):
    qml.RX(w[0], wires=0)
    qml.RZ(w[1], wires=0)
    return qml.state()

# --- OPTIMIZATION EXECUTION HELPER ---
def run_quantum_path(circuit_fn, state_fn, init_weights, opt, steps, H):
    weights = np.array(init_weights, requires_grad=True)
    history = []
    for _ in range(steps):
        weights, cost = opt.step_and_cost(lambda w: circuit_fn(w, H), weights)
        history.append(float(cost))
    final_state = np.real(state_fn(weights))
    return history[-1], np.round(final_state, 4), history

# --- MAIN ENGINE ---
def run_engine():
    print("==================================================")
    print("   QUANTUM AI MATH ENGINE: 10-PATH BENCHMARK     ")
    print("==================================================\n")

    # DYNAMIC INPUT
    print("--- Enter Linear System Parameters (Ax = b) ---")
    try:
        a00 = float(input("Enter A[0,0] (default 1.0): ") or 1.0)
        a01 = float(input("Enter A[0,1] (default 0.2): ") or 0.2)
        a10 = float(input("Enter A[1,0] (default 0.2): ") or 0.2)
        a11 = float(input("Enter A[1,1] (default 1.0): ") or 1.0)
        
        b0 = float(input("Enter b[0] (default 1.0): ") or 1.0)
        b1 = float(input("Enter b[1] (default 0.0): ") or 0.0)
    except ValueError:
        print("\nInvalid input! Using default matrix values.")
        a00, a01, a10, a11, b0, b1 = 1.0, 0.2, 0.2, 1.0, 1.0, 0.0

    A = np.array([[a00, a01], [a10, a11]], requires_grad=False)
    b = np.array([b0, b1], requires_grad=False)
    H = build_hamiltonian(A, b)

    STEPS = 50
    results = {}

    print("\nRunning 10 Solution Strategies...\n")

    # Path 1: RY + GD
    cost, sol, hist = run_quantum_path(circuit_ry, state_ry, [0.5], qml.GradientDescentOptimizer(0.1), STEPS, H)
    results["Path 1 (VQLS: RY + GD)"] = {"cost": cost, "sol": sol, "hist": hist}

    # Path 2: Rot + Adam
    cost, sol, hist = run_quantum_path(circuit_rot, state_rot, [0.5, 0.1, -0.2], qml.AdamOptimizer(0.08), STEPS, H)
    results["Path 2 (VQLS: Rot + Adam)"] = {"cost": cost, "sol": sol, "hist": hist}

    # Path 3: RX_RZ + Adagrad
    cost, sol, hist = run_quantum_path(circuit_rx_rz, state_rx_rz, [0.3, -0.1], qml.AdagradOptimizer(0.1), STEPS, H)
    results["Path 3 (VQLS: RX+RZ + Adagrad)"] = {"cost": cost, "sol": sol, "hist": hist}

    # Path 4: Rot + RMSProp
    cost, sol, hist = run_quantum_path(circuit_rot, state_rot, [0.1, 0.2, 0.3], qml.RMSPropOptimizer(0.05), STEPS, H)
    results["Path 4 (VQLS: Rot + RMSProp)"] = {"cost": cost, "sol": sol, "hist": hist}

    # Path 5: RY + Momentum
    cost, sol, hist = run_quantum_path(circuit_ry, state_ry, [0.2], qml.MomentumOptimizer(0.05), STEPS, H)
    results["Path 5 (VQLS: RY + Momentum)"] = {"cost": cost, "sol": sol, "hist": hist}

    # Path 6: RX_RZ + Adam
    cost, sol, hist = run_quantum_path(circuit_rx_rz, state_rx_rz, [0.5, 0.5], qml.AdamOptimizer(0.05), STEPS, H)
    results["Path 6 (VQLS: RX+RZ + Adam)"] = {"cost": cost, "sol": sol, "hist": hist}

    # Path 7: RY + Adagrad
    cost, sol, hist = run_quantum_path(circuit_ry, state_ry, [0.8], qml.AdagradOptimizer(0.1), STEPS, H)
    results["Path 7 (VQLS: RY + Adagrad)"] = {"cost": cost, "sol": sol, "hist": hist}

    # Path 8: Extended Rot + Adam (100 steps)
    cost, sol, hist = run_quantum_path(circuit_rot, state_rot, [0.5, 0.1, -0.2], qml.AdamOptimizer(0.08), 100, H)
    results["Path 8 (VQLS: Rot + Extended Adam)"] = {"cost": cost, "sol": sol, "hist": hist[:STEPS+1]}

    # Path 9: Classical Direct Inversion
    x_exact = np.linalg.solve(A, b)
    norm_exact = np.round(x_exact / np.linalg.norm(x_exact), 4)
    results["Path 9 (Classical Inversion)"] = {"cost": 0.0, "sol": norm_exact, "hist": [0.0]*(STEPS)}

    # Path 10: Classical Least-Squares
    x_lstsq, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    norm_lstsq = np.round(x_lstsq / np.linalg.norm(x_lstsq), 4)
    results["Path 10 (Classical SVD/LstSq)"] = {"cost": 0.0, "sol": norm_lstsq, "hist": [0.0]*(STEPS)}

    # --- RANKING ---
    ranked = sorted(results.items(), key=lambda x: x[1]["cost"])

    print("==================================================")
    print("            10-PATH LEADERBOARD RESULTS           ")
    print("==================================================")
    for rank, (name, data) in enumerate(ranked, 1):
        print(f"Rank #{rank:02d}: {name}")
        print(f"  ├── Final Error (Cost): {data['cost']:.6f}")
        print(f"  └── Solution Vector |x>: {data['sol']}\n")

    # --- PLOTTING ---
    plt.figure(figsize=(10, 6))
    for name, data in results.items():
        if "Classical" not in name:
            plt.plot(data["hist"], label=name)
    plt.axhline(0.0, color="black", linestyle="--", label="Classical Baseline")
    plt.title("Convergence Comparison Across 10 Solution Strategies")
    plt.xlabel("Optimization Steps")
    plt.ylabel("Cost (Error)")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig("convergence_comparison.png", dpi=300)
    print("📊 10-Path comparison graph saved to 'convergence_comparison.png'!")

if __name__ == "__main__":
    run_engine()