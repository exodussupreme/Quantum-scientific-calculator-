# ⚛️ Quantum AI Math Engine: Multi-Path VQLS Benchmark

A hybrid quantum-classical linear solver built with **PennyLane**. This engine solves systems of linear equations ($Ax = b$) by encoding matrices into quantum Hamiltonians and benchmarking multiple quantum ansätze against classical numerical methods.

## 🚀 Key Features
- **Variational Quantum Linear Solver (VQLS):** Maps matrix inversion to ground-state energy optimization.
- **Multi-Path Optimization Engine:** Automatically compares and ranks standard vs. highly expressive quantum circuits (Adam vs. Gradient Descent).
- **Classical Benchmark:** Solves exact vectors via NumPy for fidelity validation.
- **Automated Performance Tracking:** Plots optimization loss convergence curves automatically.

## 📊 Benchmark Leaderboard Sample
```text
Rank #1: Classical Exact (NumPy)          | Error: 0.000000
Rank #2: Expressive VQLS (Rot + Adam)     | Error: 0.000104
Rank #3: Standard VQLS (RY + GradDescent) | Error: 0.001160