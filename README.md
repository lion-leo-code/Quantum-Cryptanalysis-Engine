# Quantum Cryptanalysis Engine & Shor's Algorithm Simulator

A Python implementation of **Shor's factoring algorithm** built from genuine quantum circuits
(quantum phase estimation, modular-multiplication unitaries, quantum Fourier transform),
executed on the **Qiskit Aer** simulator, with classical post-processing (continued fractions, gcd),
an end-to-end **toy RSA attack**, **benchmarks** against trial division and Pollard's rho, and a
**Streamlit** front end.

> **Scope and honesty statement.** Everything quantum here is *simulated on a classical computer*
> (ideal, noiseless Aer state-vector simulation). The simulation cost grows exponentially with the
> number of qubits, so this project handles only toy moduli (N ≤ 255 supported, N ≤ 63 benchmarked by
> default). **It cannot break real-world RSA and makes no claim about quantum hardware performance
> or quantum speedup.** Real RSA moduli have 2048+ bits.

## What it does

1. **Factors** small odd composites using order finding on simulated quantum circuits. The factors
   come only from measured circuit outcomes. No classical factoring routine is used inside Shor.
2. **Explains every failed attempt** (zero phase, odd order, a^(r/2) ≡ −1 mod N, ...) with the
   mathematical reason.
3. **Breaks a toy RSA key** end to end: public key → Shor factors n → private exponent d → decrypt.
4. **Benchmarks** simulated Shor against trial division and Pollard's rho with repeats, fixed seeds,
   verified outputs and recorded environment metadata.
5. **Visualises** measurement distributions and scaling in an interactive Streamlit app.

## Quick start

Requires Python 3.11.

```powershell
git clone https://github.com/lion-leo-code/Quantum-Cryptanalysis-Engine.git
cd quantum-cryptanalysis-engine
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q                      # run the test suite
streamlit run app/streamlit_app.py       # launch the front end
```

Run the benchmark from the command line:

```powershell
python scripts/run_benchmarks.py --repeats 5      # writes results/benchmark.csv + .meta.json
```

Use as a library:

```python
from qce.shor.algorithm import shor_factor

result = shor_factor(21, seed=1)
print(result.factors)      # e.g. (3, 7)
print(result.explain())    # attempt-by-attempt trace, including failures
```

## Background mathematics

### RSA and why factoring matters
For N = pq, the public key is (N, e) and the private exponent is d ≡ e⁻¹ (mod λ(N)) with
λ(N) = lcm(p−1, q−1). Knowing p or q gives d immediately, so breaking RSA is equivalent to factoring N.

### From factoring to order finding
Choose a coprime to N. The order r is the least r > 0 with aʳ ≡ 1 (mod N). If r is even and
a^(r/2) ≢ −1 (mod N), then gcd(a^(r/2) ± 1, N) are non-trivial factors. This reduction is classical.
Finding r is the hard step and the part done by the quantum circuit.

### Modular multiplication as a unitary
U_a|y⟩ = |ay mod N⟩ is a permutation of the computational basis (for y < N, gcd(a, N) = 1), hence
unitary. States y ≥ N map to themselves so the operator fits an n-qubit register,
n = ⌈log₂ N⌉. Its eigenvalues are e^(2πi s/r), s = 0..r−1, and |1⟩ is a uniform superposition of
the corresponding eigenvectors.

### Quantum phase estimation
With t = 2n counting qubits, qubit j controls U_a^(2^j) = U_(a^(2^j) mod N). An inverse QFT on the
counting register yields an integer k with k/2^t ≈ s/r for a random s.

### Quantum Fourier transform
The QFT implements the DFT on amplitudes, built from Hadamard, controlled-phase and SWAP gates. It is
verified against the DFT matrix in the tests.

### Continued fractions
The best rational approximation to k/2^t with denominator < N gives s/r (in lowest terms). If s and r
share a factor, multiples of the denominator are tested until aᶜ ≡ 1 (mod N).

## Architecture

```
src/qce/
  classical/      rsa, number_theory, shor_classical (pre/post-processing), trial_division, pollards_rho
  quantum/        modular_arithmetic, qft, qpe, order_finding   (circuit construction)
  simulation/     executor                                       (runs circuits on Aer)
  shor/           algorithm (orchestration), rsa_attack
  benchmarking/   datasets, harness, io
  visualisation/  plots, tables
app/              streamlit_app.py
scripts/          run_benchmarks.py
tests/            pytest suite
```

Dependency direction: classical ← quantum ← simulation ← shor ← benchmarking ← visualisation.

## Benchmarking methodology

- Inputs are verified semiprimes. Every returned factor is checked (n % factor == 0, non-trivial).
- Each (algorithm, instance) is repeated with fixed seeds; medians are reported.
- Two kinds of cost are recorded: **wall-clock time** (`time.perf_counter`) and a
  **machine-independent work counter** (divisions for trial division, loop iterations for Pollard's
  rho, shots for Shor). Counters are algorithm-specific and not comparable across algorithms.
- Shor's wall-clock time is the cost of *simulating* the circuit classically. It reflects the
  exponential cost of state-vector simulation, not quantum-hardware time.
- Software versions and hardware details are saved next to every result file (`.meta.json`).

## Results

All numbers below come from `results/benchmark.csv` (5 repeats per instance, seed 0; software versions and
hardware are in `results/benchmark.meta.json`). Every trial returned a verified non-trivial factor
(success rate and correct rate 1.0 for all algorithms and instances). Times are medians in seconds.
Work counters are divisions (trial division) and loop iterations (Pollard's rho); they are
algorithm-specific and not comparable with each other.

### Small moduli: simulated Shor vs the classical baselines

| N | simulated qubits | Shor mean attempts | Shor (simulated) | Pollard's rho | Trial division |
|---:|---:|---:|---:|---:|---:|
| 15 | 12 | 1.6 | 0.0754 | 0.000081 | 0.000006 |
| 21 | 15 | 2.6 | 0.3283 | 0.000023 | 0.000004 |
| 33 | 18 | 1.2 | 0.1886 | 0.000018 | 0.000002 |
| 35 | 18 | 1.4 | 0.2528 | 0.000019 | 0.000002 |
| 39 | 18 | 1.2 | 0.1898 | 0.000015 | 0.000002 |
| 51 | 18 | 1.2 | 0.1719 | 0.000019 | 0.000002 |
| 55 | 18 | 1.2 | 0.1976 | 0.000016 | 0.000002 |
| 57 | 18 | 1.4 | 0.1867 | 0.000017 | 0.000002 |

### Larger moduli: classical algorithms only

| bits | N | trial division: divisions | Pollard's rho: iterations | trial division: time | Pollard's rho: time |
|---:|---:|---:|---:|---:|---:|
| 16 | 54,731 | 115 | 10 | 0.000012 | 0.000028 |
| 20 | 802,117 | 411 | 14 | 0.000041 | 0.000026 |
| 24 | 11,305,471 | 1,630 | 30 | 0.000182 | 0.000039 |
| 28 | 219,174,071 | 7,072 | 90 | 0.000804 | 0.000073 |
| 32 | 3,525,171,983 | 26,946 | 198 | 0.003556 | 0.000247 |
| 36 | 40,690,930,849 | 98,331 | 559 | 0.012979 | 0.000625 |
| 40 | 775,698,411,269 | 433,540 | 600 | 0.035711 | 0.000520 |

### Observations

- **Correctness.** Simulated Shor factored all eight odd semiprimes from 15 to 57 in every repeat, using
  measured circuit outcomes only. Mean attempts per factorisation ranged from 1.2 to 2.6, consistent with
  Shor being probabilistic (some bases fail and are retried).
- **Simulation is far slower than the classical algorithms at these sizes.** At N = 35 the simulated Shor
  circuit took about 0.25 s, against about 2 µs for trial division and about 19 µs for Pollard's rho, so
  it was roughly four to five orders of magnitude slower than the classical methods. This measures the cost of
  simulating the circuit on a classical machine. It is not a statement about quantum hardware.
- **Simulated qubit count grows with N.** The circuit uses 3n qubits where n = ⌈log₂ N⌉ (12, 15, 18 qubits
  here). A state-vector simulator stores 2^(qubits) amplitudes, which is why the benchmark stops at N ≤ 63.
  Within these eight instances the wall-clock times do not follow a clean trend: the 5-repeat standard
  deviations are comparable to the means, and N = 21 was slower mainly because it needed more attempts on average.
  The data therefore do not support a fitted scaling law for the simulation cost.
- **Trial division scales roughly as √N.** The divisions counter grows by a factor of about 3.6 to 4.4
  for each additional 4 bits (115 → 433,540 from 16 to 40 bits), as expected for a cost bounded by √N.
- **Pollard's rho grows much more slowly.** Iterations rise from 10 to 600 over the same range, an increase of
  about 60×, roughly in line with the N^(1/4) behaviour expected for rho. Each bit length is represented by
  one semiprime, so individual points are noisy (for example, rho's time at 40 bits is slightly lower than at
  36 bits).
- **Crossover between the classical methods.** At 16 bits trial division was faster than Pollard's rho
  (12 µs vs 28 µs); from 20 bits upward rho was faster, and at 40 bits it was about 70 times faster
  (0.00052 s vs 0.0357 s).

### What these results do not show

- They do **not** show a quantum speedup. Shor was run only as a classical simulation, on 4- to 6-bit
  moduli, so no comparison of quantum and classical asymptotic cost can be drawn.
- They say nothing about noise, error correction or real quantum hardware.
- Shor was measured only for N ≤ 63, with 5 repeats and one machine. Wall-clock times are noisy
  (see the standard-deviation column in the CSV).
- Nothing here bears on the security of real RSA keys (2048+ bits).

## Limitations

- Ideal, noiseless simulation only; no hardware noise model or error correction.
- The modular-multiplication operator is a dense permutation matrix, not a gate-level arithmetic
  circuit (e.g. Beauregard's adder-based construction), so circuit-cost metrics do not reflect an
  efficient implementation. This also caps the register at 8 qubits (N ≤ 255).
- Shor is run only on toy moduli; the simulator's cost grows exponentially with qubit count.
- Nothing here estimates the resources needed to attack production RSA.

## Future work

- Gate-level modular exponentiation (Beauregard / Draper-style adders) and measured circuit depth.
- Noise models and execution on real quantum hardware via IBM Quantum.
- Comparison with the semiclassical (one-control-qubit) QFT variant to reduce qubit count.

## References

- P. W. Shor, "Polynomial-Time Algorithms for Prime Factorization and Discrete Logarithms on a
  Quantum Computer", *SIAM J. Computing* 26(5), 1997.
- M. A. Nielsen and I. L. Chuang, *Quantum Computation and Quantum Information*, Cambridge
  University Press, 2010 (ch. 5: QFT, phase estimation, order finding).
- S. Beauregard, "Circuit for Shor's algorithm using 2n+3 qubits", *Quantum Information &
  Computation* 3(2), 2003.
- R. L. Rivest, A. Shamir, L. Adleman, "A Method for Obtaining Digital Signatures and Public-Key
  Cryptosystems", *Comm. ACM* 21(2), 1978.
- J. M. Pollard, "A Monte Carlo method for factorization", *BIT* 15, 1975.
- Qiskit and Qiskit Aer documentation: https://qiskit.org

## License

MIT. See `LICENSE`.
