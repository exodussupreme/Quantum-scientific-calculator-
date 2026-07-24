# ⚛️ Quantum AI Math Engine (10-Path VQLS Benchmark)

An intermediate-level hybrid quantum-classical math engine built with **PennyLane**, **NumPy**, and **Matplotlib**. This solver uses the **Variational Quantum Linear Solver (VQLS)** algorithm to solve linear equation systems ($Ax = b$) by encoding matrices into quantum Hamiltonians and benchmarking multiple quantum ansätze against classical numerical solvers.

---

## 🌟 Key Features

* **Quantum Hamiltonian Mapping:** Automatically converts linear matrix systems ($Ax = b$) into quantum observable operators ($I, X, Z$).
* **10-Path Benchmarking Suite:** Simultaneously runs 10 competing quantum and classical solution strategies using distinct circuit geometries (`RY`, `Rot`, `RX+RZ`) and adaptive optimizers (`Adam`, `Adagrad`, `RMSProp`, `SGD`, `Momentum`).
* **Dynamic User Input:** Accepts custom matrix and vector parameters with fallback error handling for reliable execution.
* **Automated Leaderboard & Evaluation:** Ranks all 10 paths by lowest final error (cost) and outputs an exact comparison against classical ground-truth baselines (`NumPy` SVD and Matrix Inversion).
* **Convergence Visualization:** Automatically tracks optimization curves across all paths and saves loss comparison plots (`convergence_comparison.png`).

---

## 📊 10-Path Architecture Overview

| Path # | Strategy Type | Quantum Gate Layout (Ansatz) | Classical Optimizer |
| :--- | :--- | :--- | :--- |
| **Path 1** | Standard VQLS | Single `RY` Gate | `GradientDescent` |
| **Path 2** | Expressive VQLS | Full 3-parameter `Rot` Gate | `Adam` |
| **Path 3** | Adaptive VQLS | `RX` + `RZ` Gates | `Adagrad` |
| **Path 4** | Expressive VQLS | Full 3-parameter `Rot` Gate | `RMSProp` |
| **Path 5** | Momentum VQLS | Single `RY` Gate | `Momentum` |
| **Path 6** | Flexible VQLS | `RX` + `RZ` Gates | `Adam` |
| **Path 7** | Standard VQLS | Single `RY` Gate | `Adagrad` |
| **Path 8** | Extended VQLS | Full `Rot` Gate (100 Steps) | `Adam` |
| **Path 9** | Classical Direct | Exact Matrix Inversion ($A^{-1}b$) | `NumPy Solver` |
| **Path 10** | Classical LstSq | SVD Least-Squares Approximation | `NumPy LstSq` |

---

## 📈 Leaderboard Output Sample

```text
==================================================
            10-PATH LEADERBOARD RESULTS           
==================================================
Rank #01: Path 9 (Classical Inversion)        | Final Error: 0.000000
Rank #02: Path 10 (Classical SVD/LstSq)       | Final Error: 0.000000
Rank #03: Path 4 (VQLS: Rot + RMSProp)        | Final Error: 0.800002
Rank #04: Path 8 (VQLS: Rot + Extended Adam)  | Final Error: 0.800008
Rank #05: Path 2 (VQLS: Rot + Adam)           | Final Error: 0.800026
Rank #06: Path 5 (VQLS: RY + Momentum)        | Final Error: 0.802791
Rank #07: Path 3 (VQLS: RX+RZ + Adagrad)      | Final Error: 0.806450
Rank #08: Path 7 (VQLS: RY + Adagrad)         | Final Error: 0.900328
Rank #09: Path 1 (VQLS: RY + GD)              | Final Error: 0.914401
Rank #10: Path 6 (VQLS: RX+RZ + Adam)         | Final Error: 1.000034
