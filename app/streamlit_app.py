"""Streamlit front end for the Quantum Cryptanalysis Engine & Shor's Algorithm Simulator.

Run from the project root:   streamlit run app/streamlit_app.py

Everything shown here is produced by the same tested library functions used by the scripts.
Shor's algorithm is SIMULATED classically on Qiskit Aer (ideal, noiseless); nothing in this
app measures or predicts the performance of real quantum hardware.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from qce.benchmarking.datasets import classical_instances, shor_instances
from qce.benchmarking.harness import ALGORITHMS, run_benchmark
from qce.benchmarking.io import load_records_csv, records_to_dataframe, summarise
from qce.classical.shor_classical import check_shor_preconditions
from qce.quantum.order_finding import build_order_finding_circuit
from qce.quantum.qpe import counts_to_outcomes
from qce.shor.algorithm import shor_factor
from qce.shor.rsa_attack import break_toy_rsa
from qce.simulation.executor import run_counts
from qce.visualisation.plots import plot_outcome_histogram, plot_scaling, plot_shor_simulation_cost
from qce.visualisation.tables import attempts_to_dataframe

st.set_page_config(page_title="Quantum Cryptanalysis Engine", layout="wide")

st.title("Quantum Cryptanalysis Engine & Shor's Algorithm Simulator")
st.warning(
    "**Simulation, not hardware.** The quantum circuits run on a classical computer "
    "(Qiskit Aer, ideal and noiseless). Their cost grows exponentially with the number of qubits, "
    "so timings here say nothing about real quantum computers. This tool cannot break real-world "
    "RSA keys: it only handles toy moduli (N <= 255, in practice N <= 63 or 127)."
)

# --------------------------------------------------------------------------- #
# Sidebar: shared size limit
# --------------------------------------------------------------------------- #
allow_larger = st.sidebar.checkbox(
    "Allow N up to 127 (slow)", value=False, key="allow_larger",
    help="N <= 63 uses at most 18 qubits (about a second per circuit run on a typical PC). "
         "64 <= N <= 127 uses 21 qubits and can take 10+ seconds per run.",
)
N_MAX = 127 if allow_larger else 63
st.sidebar.markdown(f"Current limit: **N <= {N_MAX}**")

tab_factor, tab_rsa, tab_bench = st.tabs(["Factor with Shor", "Break a toy RSA key", "Benchmarks"])


@st.cache_data(show_spinner=False)
def sample_distribution(n: int, a: int, shots: int, seed: int) -> tuple[dict[int, int], int]:
    """Measure the order-finding circuit for base a `shots` times; returns ({k: count}, t)."""
    circuit = build_order_finding_circuit(a, n)
    counts = counts_to_outcomes(run_counts(circuit, shots=shots, seed=seed))
    return counts, circuit.num_clbits


# --------------------------------------------------------------------------- #
# Tab 1: factor a number
# --------------------------------------------------------------------------- #
with tab_factor:
    st.subheader("Factor an odd composite number")
    st.caption(
        "Quantum step: phase estimation of the modular-multiplication unitary U_a|y> = |a*y mod N> "
        "(simulated). Classical steps: continued fractions to recover the order r, then gcd(a^(r/2) +- 1, N)."
    )
    c1, c2, c3, c4 = st.columns(4)
    n_in = c1.number_input("N to factor", min_value=15, max_value=N_MAX, value=21, step=1, key="shor_n")
    seed_in = c2.number_input("Random seed", min_value=0, value=1, step=1, key="shor_seed")
    shots_in = c3.selectbox("Shots per attempt", [1, 16, 64], index=0, key="shor_shots")
    attempts_in = c4.slider("Max attempts (bases)", 1, 30, 12, key="shor_max_attempts")

    if st.button("Run Shor simulation", key="shor_run", type="primary"):
        try:
            check_shor_preconditions(int(n_in))
        except ValueError as exc:
            st.session_state.pop("shor_result", None)
            st.error(str(exc))
        else:
            with st.spinner("Building and simulating the order-finding circuits..."):
                st.session_state["shor_result"] = shor_factor(
                    int(n_in), seed=int(seed_in), shots_per_attempt=int(shots_in),
                    max_attempts=int(attempts_in),
                )

    result = st.session_state.get("shor_result")
    if result is not None:
        if result.success:
            p, q = result.factors
            st.success(f"N = {result.n} = {p} x {q}   (base a = {result.base}, period r = {result.period})")
        else:
            st.error(f"No factors found for N = {result.n} after {result.num_attempts} attempt(s).")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Attempts", result.num_attempts)
        m2.metric("Total shots", result.total_shots)
        m3.metric("Qubits simulated", result.attempts[0].num_qubits)
        m4.metric("Runtime (s)", f"{result.total_runtime_seconds:.2f}")

        st.markdown("**Every examined measurement, with its post-processing**")
        st.dataframe(attempts_to_dataframe(result), width="stretch", hide_index=True)
        with st.expander("Full text trace (explains each failed attempt)"):
            st.code(result.explain(), language="text")

        st.markdown("**Measurement distribution of the order-finding circuit**")
        bases = [att.base for att in result.attempts]
        base_pick = st.selectbox("Base a", bases, index=len(bases) - 1, key="dist_base")
        dist_shots = st.select_slider("Shots", [500, 1000, 2000, 4000], value=2000, key="dist_shots")
        counts, t = sample_distribution(result.n, int(base_pick), int(dist_shots), int(seed_in))
        period = result.period if (result.success and base_pick == result.base) else None
        st.pyplot(plot_outcome_histogram(counts, t, period=period))
        st.caption(
            "The phase register concentrates near multiples of 2^t / r (dashed lines, shown when the "
            "order r of the successful base is known). Measuring 0 carries no information about r."
        )

# --------------------------------------------------------------------------- #
# Tab 2: toy RSA
# --------------------------------------------------------------------------- #
with tab_rsa:
    st.subheader("Break a toy RSA key")
    st.caption(
        "Textbook RSA with tiny primes. The attacker uses only the public key (n, e) and the ciphertext: "
        "Shor finds a factor of n, the private exponent d is rebuilt, and the message is decrypted."
    )
    r1, r2, r3, r4 = st.columns(4)
    p_in = r1.number_input("Prime p", min_value=3, max_value=N_MAX, value=5, step=1, key="rsa_p")
    q_in = r2.number_input("Prime q", min_value=3, max_value=N_MAX, value=11, step=1, key="rsa_q")
    m_in = r3.number_input("Message (integer < n)", min_value=0, value=42, step=1, key="rsa_m")
    rseed = r4.number_input("Random seed", min_value=0, value=1, step=1, key="rsa_seed")

    if st.button("Generate key, encrypt, and attack", key="rsa_run", type="primary"):
        p_val, q_val = int(p_in), int(q_in)
        if p_val * q_val > N_MAX:
            st.session_state.pop("rsa_result", None)
            st.error(f"n = p*q = {p_val * q_val} exceeds the current limit N <= {N_MAX}. "
                     "Choose smaller primes or enable the larger limit in the sidebar.")
        else:
            try:
                with st.spinner("Attacking with simulated Shor..."):
                    st.session_state["rsa_result"] = break_toy_rsa(
                        p_val, q_val, int(m_in), seed=int(rseed)
                    )
            except (ValueError, TypeError) as exc:
                st.session_state.pop("rsa_result", None)
                st.error(str(exc))

    rsa = st.session_state.get("rsa_result")
    if rsa is not None:
        a1, a2 = st.columns(2)
        with a1:
            st.markdown("**Victim (public information)**")
            st.write(f"Public key: n = {rsa.public.n}, e = {rsa.public.e}")
            st.write(f"Message m = {rsa.message}  ->  ciphertext c = m^e mod n = {rsa.ciphertext}")
        with a2:
            st.markdown("**Attacker**")
            if rsa.shor.success:
                f1, f2 = rsa.shor.factors
                st.write(f"Shor factored n = {rsa.public.n} = {f1} x {f2} "
                         f"({rsa.shor.num_attempts} attempt(s))")
                st.write(f"Recovered private exponent d = {rsa.recovered.d}")
                st.write(f"Decrypted ciphertext: {rsa.decrypted}")
            else:
                st.write("Shor's algorithm did not find a factor within the attempt limit.")
        if rsa.success:
            st.success(f"Attack succeeded: recovered d = {rsa.recovered.d} matches the real private key "
                       f"and the message {rsa.decrypted} was decrypted.")
        else:
            st.error("Attack did not succeed (try another seed or more attempts).")
        with st.expander("Shor trace"):
            st.dataframe(attempts_to_dataframe(rsa.shor), width="stretch", hide_index=True)
        st.info("Real RSA moduli have 2048+ bits. Breaking them with Shor's algorithm needs millions of "
                "error-corrected qubits, far beyond this simulator and today's hardware.")

# --------------------------------------------------------------------------- #
# Tab 3: benchmarks
# --------------------------------------------------------------------------- #
with tab_bench:
    st.subheader("Benchmark: Shor (simulated) vs trial division vs Pollard's rho")
    st.caption(
        "Work counters (divisions / loop iterations / shots) are algorithm-specific and not comparable "
        "with each other. Shor's wall-clock time is the cost of classically simulating its circuit."
    )
    source = st.radio("Data source", ["Saved results file", "Upload CSV", "Run a new benchmark"],
                      horizontal=True, key="bench_source")
    df: pd.DataFrame | None = None
    meta_path: Path | None = None

    if source == "Saved results file":
        path_in = st.text_input("Path (relative to where Streamlit was started)",
                                value="results/benchmark.csv", key="bench_path")
        path = Path(path_in)
        if path.is_file():
            try:
                df = load_records_csv(path)
                meta_path = path.with_suffix(".meta.json")
            except ValueError as exc:
                st.error(str(exc))
        else:
            st.info(f"No file at `{path}`. Create one with:  `python scripts/run_benchmarks.py`")
    elif source == "Upload CSV":
        upload = st.file_uploader("CSV written by scripts/run_benchmarks.py", type="csv", key="bench_upload")
        if upload is not None:
            try:
                df = load_records_csv(upload)
            except ValueError as exc:
                st.error(str(exc))
    else:
        b1, b2, b3 = st.columns(3)
        reps = b1.slider("Repeats", 1, 10, 2, key="bench_repeats")
        shor_cap = b2.select_slider("Largest N for Shor", [35, 63] + ([127] if allow_larger else []),
                                    value=35, key="bench_shor_cap")
        bits = b3.multiselect("Bit lengths (classical only)", [16, 20, 24, 28, 32, 36, 40],
                              default=[16, 24, 32], key="bench_bits")
        algos = st.multiselect("Algorithms", list(ALGORITHMS), default=list(ALGORITHMS), key="bench_algos")
        if st.button("Run benchmark", key="bench_run", type="primary"):
            if not algos:
                st.error("Select at least one algorithm.")
            else:
                instances = shor_instances(int(shor_cap)) + classical_instances(bits, seed=0)
                total = sum(
                    reps for inst in instances for a in algos
                    if not (a == "shor" and (inst.n > shor_cap or inst.n % 2 == 0))
                )
                bar = st.progress(0.0, text="Running benchmark...")
                done = {"n": 0}

                def tick(_record) -> None:
                    done["n"] += 1
                    bar.progress(min(1.0, done["n"] / max(1, total)),
                                 text=f"{done['n']}/{total} trials")

                records = run_benchmark(instances, algorithms=algos, repeats=reps, seed=0,
                                        shor_max_n=int(shor_cap), on_record=tick)
                bar.empty()
                st.session_state["bench_df"] = records_to_dataframe(records)
        df = st.session_state.get("bench_df")

    if df is not None and not df.empty:
        summary = summarise(df)
        wrong = int((~df["correct"]).sum())
        st.write(f"{len(df)} trials, {df['algorithm'].nunique()} algorithm(s); "
                 f"{wrong} trial(s) returned no valid factor.")
        st.dataframe(summary, width="stretch", hide_index=True)
        st.download_button("Download raw results (CSV)", df.to_csv(index=False).encode("utf-8"),
                           file_name="benchmark.csv", mime="text/csv", key="bench_download")
        if summary["kind"].eq("classical").any():
            st.pyplot(plot_scaling(summary, "work_median"))
        st.pyplot(plot_scaling(summary, "time_median_s"))
        if (summary["algorithm"] == "shor").any():
            st.pyplot(plot_shor_simulation_cost(summary))
        if meta_path is not None and meta_path.is_file():
            with st.expander("Run metadata (software versions, hardware, configuration)"):
                st.json(json.loads(meta_path.read_text(encoding="utf-8")))