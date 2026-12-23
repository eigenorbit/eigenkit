# References

This page collects the papers that the algorithm pages cite. The original papers state
the formal guarantees. The reviews and tutorials are there to build intuition.

## IQAE: amplitude estimation

These papers cover iterative quantum amplitude estimation (IQAE).

- **The original paper.** D. Grinko, J. Gacon, C. Zoufal, S. Woerner, *Iterative Quantum
  Amplitude Estimation*, npj Quantum Information (2021),
  [arXiv:1912.05559](https://arxiv.org/abs/1912.05559). This library follows its adaptive
  schedule and its construction of the confidence interval.
- **The background.** G. Brassard, P. Høyer, M. Mosca, A. Tapp, *Quantum Amplitude
  Amplification and Estimation* (2000),
  [arXiv:quant-ph/0005055](https://arxiv.org/abs/quant-ph/0005055). This paper gives the
  Grover operator and the formulation \(a = \sin^2\theta\).
- **The limitations.** Y. Suzuki et al., *Amplitude estimation without phase estimation*
  (2019), [arXiv:1904.10246](https://arxiv.org/abs/1904.10246); K. Miyamoto, *On the bias
  in iterative quantum amplitude estimation* (2023),
  [arXiv:2311.16560](https://arxiv.org/abs/2311.16560). These two papers discuss the
  limitations of the method.

## HHL: linear systems

These papers cover the Harrow-Hassidim-Lloyd (HHL) algorithm for systems of linear
equations.

- **The original paper.** A. Harrow, A. Hassidim, S. Lloyd, *Quantum algorithm for linear
  systems of equations*, Phys. Rev. Lett. (2009),
  [arXiv:0811.3171](https://arxiv.org/abs/0811.3171).
- **A review.** D. Dervovic et al., *Quantum linear systems algorithms: a primer* (2018),
  [arXiv:1802.08227](https://arxiv.org/abs/1802.08227).
- **A walkthrough.** A. Morrell et al., *Step-by-Step HHL Algorithm Walkthrough* (2021),
  [arXiv:2108.09004](https://arxiv.org/abs/2108.09004). It works through a numerical
  example at the level of detail that this implementation uses.
- **The limitations and later work.** A. Childs, R. Kothari, R. Somma, *Quantum algorithm
  for systems of linear equations with exponentially improved dependence on precision*
  (2017), [arXiv:1511.02306](https://arxiv.org/abs/1511.02306);
  M. E. S. Morales et al., *Quantum Linear System Solvers: A Survey of Algorithms and
  Applications* (2024), [arXiv:2411.02522](https://arxiv.org/abs/2411.02522).
- **Hamiltonian simulation.** These papers concern the evolution \(e^{iAt}\) that the
  `"honest"` mode builds. S. Lloyd, *Universal Quantum Simulators*, Science (1996),
  [DOI:10.1126/science.273.5278.1073](https://doi.org/10.1126/science.273.5278.1073);
  A. M. Childs, Y. Su, M. C. Tran, N. Wiebe, S. Zhu, *Theory of Trotter Error with
  Commutator Scaling*, Phys. Rev. X 11, 011020 (2021),
  [DOI:10.1103/PhysRevX.11.011020](https://doi.org/10.1103/PhysRevX.11.011020). The
  preprint of the second paper, [arXiv:1912.08854](https://arxiv.org/abs/1912.08854), has
  the title *A Theory of Trotter Error*. Its Theorem 11 establishes the form of the error
  bound with commutator scaling, which `trotter_steps` and `trotter_order` rely on. This
  library writes that bound for Pauli terms, where every commutator norm is `0` or `2`.
  The theorem is stated only up to an order of magnitude, so the explicit constants that
  this library uses do not come from it. Instead, tests fix them by comparing the bound
  with \(\lVert A_\mathrm{eff} - A \rVert\), computed exactly.
- **The cost of the Pauli decomposition.** There are \(4^n\) Pauli strings on \(n\)
  qubits, so a generic matrix has \(\Theta(4^n)\) terms. For the decomposition itself,
  L. Hantzko, L. Binkowski, S. Gupta, *Tensorized Pauli decomposition algorithm*,
  Phys. Scr. 99, 085128 (2024), [arXiv:2310.13421](https://arxiv.org/abs/2310.13421),
  works by slicing and adding matrices instead of multiplying them. For tridiagonal
  matrices, the exact count is \((n+1)2^n\) in general (Proposition 1) and
  \((n+2)2^{n-1}\) when the matrix is real and symmetric (Corollary 2). Both counts are
  in B. Arseniev, D. Guskov, R. Sengupta, J. Biamonte, I. Zacharov, *Tridiagonal matrix
  decomposition for Hamiltonian simulation on a quantum computer*, Phys. Rev. A 109,
  052629 (2024),
  [arXiv:2310.00121](https://arxiv.org/abs/2310.00121). The second count gives the 576
  terms that the [scaling table](hhl.md#guarantees-and-limits) reports at \(n = 7\). The
  following paper explains why the Pauli input model, which is a linear combination of
  unitaries (LCU), and the sparse-access input model are *distinct*: A. Gilyén, Y. Su,
  G. H. Low, N. Wiebe, *Quantum singular value transformation and beyond: exponential
  improvements for quantum matrix arithmetics*, STOC 2019,
  [arXiv:1806.01838](https://arxiv.org/abs/1806.01838).
- **The eigenvalue inversion as arithmetic.** The inversion would become a uniform family
  of circuits if the angle were computed from the clock register with reversible
  arithmetic, instead of being tabulated bucket by bucket. Circuits for the functions
  involved, including the arcsine, are in T. Häner, M. Roetteler, K. M. Svore,
  *Optimizing Quantum Circuits for Arithmetic* (2018),
  [arXiv:1805.12445](https://arxiv.org/abs/1805.12445).
- **The eigenvalue inversion as elementary gates.** M. Möttönen, J. J. Vartiainen,
  V. Bergholm, M. M. Salomaa, *Transformation of quantum states using uniformly
  controlled rotations*, Quantum Inf. Comput. 5, 467 (2005),
  [quant-ph/0407010](https://arxiv.org/abs/quant-ph/0407010). This paper gives the
  uniformly controlled rotation and its transform of the angles. The inversion stage of
  the `"honest"` mode is built from them, with \(2^{n_l}\) `RY` gates and \(2^{n_l}\)
  controlled-NOT (`CNOT`) gates. It needs no ancillas, and the assembled circuit contains
  no multi-controlled primitive anywhere.
- **The fine print.** S. Aaronson, *Read the fine print*, Nature Physics (2015),
  [DOI:10.1038/nphys3272](https://doi.org/10.1038/nphys3272). The preprint has the title
  *Quantum Machine Learning Algorithms: Read the Fine Print*. It names four caveats:
  preparing \(|b\rangle\), applying \(e^{-iAt}\), the condition number, and the fact that
  the output is a state and not a vector.
- **Dense matrices.** L. Wossnig, Z. Zhao, A. Prakash, *A quantum linear system algorithm
  for dense matrices*, Phys. Rev. Lett. 120, 050502 (2018),
  [arXiv:1704.06174](https://arxiv.org/abs/1704.06174). For a dense matrix with a bounded
  spectral norm, it reports a quadratic speedup over the earlier quantum approaches. The
  method is built on singular value estimation and a specialised memory architecture.
  That machinery is out of the scope of this library.

## QFT: the quantum Fourier transform

These papers cover the quantum Fourier transform (QFT) and quantum phase estimation.

- **The original paper.** D. Coppersmith, *An approximate Fourier transform useful in
  quantum factoring*, IBM Research Report RC19642 (1994),
  [arXiv:quant-ph/0201067](https://arxiv.org/abs/quant-ph/0201067). It gives the circuit
  of Hadamard and controlled-phase gates that this block builds, and the approximate
  variant that drops the smallest rotations.
- **The paper that made it known.** P. W. Shor, *Polynomial-Time Algorithms for Prime
  Factorization and Discrete Logarithms on a Quantum Computer*, SIAM J. Comput. (1997),
  [arXiv:quant-ph/9508027](https://arxiv.org/abs/quant-ph/9508027).
- **Phase estimation.** A. Yu. Kitaev, *Quantum measurements and the Abelian Stabilizer
  Problem* (1995), [arXiv:quant-ph/9511026](https://arxiv.org/abs/quant-ph/9511026);
  R. Cleve, A. Ekert, C. Macchiavello, M. Mosca, *Quantum Algorithms Revisited*, Proc. R.
  Soc. Lond. A (1998),
  [arXiv:quant-ph/9708016](https://arxiv.org/abs/quant-ph/9708016). These papers give the
  construction that `QPEBlock` implements.
- **The limitations.** A. Barenco, A. Ekert, K.-A. Suominen, P. Törmä, *Approximate
  Quantum Fourier Transform and Decoherence* (1996),
  [arXiv:quant-ph/9601018](https://arxiv.org/abs/quant-ph/9601018), which studies what
  happens to the smallest phase rotations; Y. Nam, Y. Su, D. Maslov, *Approximate Quantum
  Fourier Transform with `O(n log n)` T gates* (2020),
  [arXiv:1803.04933](https://arxiv.org/abs/1803.04933).

## QAOA: combinatorial optimisation

These papers cover the Quantum Approximate Optimization Algorithm (QAOA).

- **The original paper.** E. Farhi, J. Goldstone, S. Gutmann, *A Quantum Approximate
  Optimization Algorithm* (2014), [arXiv:1411.4028](https://arxiv.org/abs/1411.4028).
- **A tutorial and a review.** A. Sturm, *Theory and Implementation of the Quantum
  Approximate Optimization Algorithm* (2023),
  [arXiv:2301.09535](https://arxiv.org/abs/2301.09535); K. Blekos et al., *A Review on
  Quantum Approximate Optimization Algorithm and its Variants* (2023),
  [arXiv:2306.09198](https://arxiv.org/abs/2306.09198).
- **The limitations.** M. Goh, *The Overlap Gap Property limits limit swapping in the
  QAOA* (2024), [arXiv:2404.06087](https://arxiv.org/abs/2404.06087).

## VQE: the variational quantum eigensolver

These papers cover the Variational Quantum Eigensolver (VQE).

- **The original paper.** A. Peruzzo, J. McClean et al., *A variational eigenvalue solver
  on a quantum processor*, Nature Communications (2014),
  [arXiv:1304.3061](https://arxiv.org/abs/1304.3061).
- **The hybrid framework.** J. R. McClean, J. Romero, R. Babbush, A. Aspuru-Guzik, *The
  theory of variational hybrid quantum-classical algorithms*, New J. Phys. (2016),
  [arXiv:1509.04279](https://arxiv.org/abs/1509.04279).
- **The mappings from fermions to qubits.** P. Jordan, E. Wigner, *Über das Paulische
  Äquivalenzverbot*, Zeitschrift für Physik 47 (1928), 631–651, which gives the original
  transformation; S. Bravyi, A. Kitaev, *Fermionic quantum computation* (2000),
  [arXiv:quant-ph/0003137](https://arxiv.org/abs/quant-ph/0003137); J. T. Seeley,
  M. J. Richard, P. J. Love, *The Bravyi-Kitaev transformation for quantum computation of
  electronic structure* (2012), [arXiv:1208.5986](https://arxiv.org/abs/1208.5986).
- **The ansatze.** J. Romero et al., *Strategies for quantum computing molecular energies
  using the unitary coupled cluster ansatz* (2018),
  [arXiv:1701.02691](https://arxiv.org/abs/1701.02691), is the reference for the unitary
  coupled cluster ansatz with single and double excitations (UCCSD). A. Kandala et al.,
  *Hardware-efficient Variational Quantum Eigensolver for Small Molecules and Quantum
  Magnets*, Nature (2017), [arXiv:1704.05018](https://arxiv.org/abs/1704.05018), is the
  reference for the hardware-efficient family.
- **A review and the limitations.** J. Tilly et al., *The Variational Quantum
  Eigensolver: a review of methods and best practices*, Physics Reports (2022),
  [arXiv:2111.05176](https://arxiv.org/abs/2111.05176). The papers on barren plateaus are
  listed under HQNN below.

## QSVC / QSVR: quantum kernels

These papers cover the quantum support vector classifier (QSVC) and the quantum support
vector regressor (QSVR), which use quantum kernels.

- **The original paper.** V. Havlíček et al., *Supervised learning with quantum enhanced
  feature spaces*, Nature (2019), [arXiv:1804.11326](https://arxiv.org/abs/1804.11326).
- **The kernel point of view.** M. Schuld, N. Killoran, *Quantum machine learning in
  feature Hilbert spaces* (2018), [arXiv:1803.07128](https://arxiv.org/abs/1803.07128).
- **The limitations.** S. Thanasilp et al., *Exponential concentration in quantum kernel
  methods* (2022), [arXiv:2208.11060](https://arxiv.org/abs/2208.11060); S. Jerbi et al.,
  *Quantum machine learning beyond kernel methods* (2023),
  [Nature Communications](https://www.nature.com/articles/s41467-023-36159-y).
- **Kernel alignment.** J. R. Glick et al., *Covariant quantum kernels for data with group
  structure*, Nature Physics (2024), [arXiv:2105.03406](https://arxiv.org/abs/2105.03406),
  is the reference for the `"svc"` loss of `align_kernel`. N. Cristianini et al., *On
  kernel-target alignment*, NeurIPS (2001), is the reference for the `"kta"` loss.
- **The optimiser.** J. C. Spall, *Multivariate stochastic approximation using a
  simultaneous perturbation gradient approximation*, IEEE Transactions on Automatic
  Control (1992), is the reference for simultaneous perturbation stochastic approximation
  (SPSA).

## HQNN: hybrid quantum neural networks

These papers cover hybrid quantum neural networks (HQNN).

- **A recent paper.** A. Abbas et al., *The power of quantum neural networks* (2021),
  [arXiv:2011.00027](https://arxiv.org/abs/2011.00027).
- **A historical review.** M. Schuld, I. Sinayskiy, F. Petruccione, *The quest for a
  Quantum Neural Network* (2014), [arXiv:1408.7005](https://arxiv.org/abs/1408.7005).
- **Trainability and data encoding.** J. McClean et al., *Barren plateaus in quantum
  neural network training landscapes* (2018),
  [arXiv:1803.11173](https://arxiv.org/abs/1803.11173); M. Schuld, R. Sweke, J. Meyer,
  *Effect of data encoding on the expressive power of variational quantum machine
  learning models* (2021), [arXiv:2008.08605](https://arxiv.org/abs/2008.08605).

## Quantum reservoir computing

- **The original paper.** K. Fujii, K. Nakajima, *Harnessing disordered quantum dynamics
  for machine learning*, Phys. Rev. Applied (2017),
  [arXiv:1602.08159](https://arxiv.org/abs/1602.08159). It uses quantum dynamics as the
  reservoir, with a trained linear readout.
- **The classical origins.** H. Jaeger, *The "echo state" approach to analysing and
  training recurrent neural networks*, GMD Report 148 (2001); W. Maass, T. Natschläger,
  H. Markram, *Real-time computing without stable states*, Neural Computation 14 (2002),
  2531–2560. Neither of these has an arXiv link, and this is not by accident: both are
  reports, not preprints.
- **Capacity and multiplexing.** K. Nakajima, K. Fujii, M. Negoro, K. Mitarai,
  M. Kitagawa, *Boosting computational power through spatial multiplexing in quantum
  reservoir computing*, Phys. Rev. Applied (2019),
  [arXiv:1803.04574](https://arxiv.org/abs/1803.04574).
- **A review.** P. Mujal, R. Martínez-Peña et al., *Opportunities in Quantum Reservoir
  Computing and Extreme Learning Machines*, Adv. Quantum Technol. (2021),
  [arXiv:2102.11831](https://arxiv.org/abs/2102.11831). It explains why dissipation, and
  not unitarity, is what gives a reservoir a memory that can be used.
- **Online reading with weak measurements.** P. Mujal, R. Martínez-Peña, G. L. Giorgi,
  M. C. Soriano, R. Zambrini, *Time-series quantum reservoir computing with weak and
  projective measurements*, npj Quantum Inf. 9, 16 (2023),
  [doi:10.1038/s41534-023-00682-z](https://doi.org/10.1038/s41534-023-00682-z). It
  compares restarting, rewinding and online protocols, and reads the reservoir online
  with weak measurements.
- **Back-action as a resource.** G. Franceschetto, M. Płodzień, M. Lewenstein, A. Acín,
  P. Mujal, *Harnessing quantum backaction for time-series processing*, Phys. Rev. X 16,
  021002 (2026), [doi:10.1103/j7f9-hfsj](https://doi.org/10.1103/j7f9-hfsj),
  [arXiv:2411.03979](https://arxiv.org/abs/2411.03979). It shows that tuning the
  measurement strength of an online reservoir improves its performance: the trade-off
  that `theta` sets in `WeakReadout`.
- **Online amplitude encoding on hardware.** G. Franceschetto, P. Mujal,
  R. Martínez-Peña, *Measurement-enabled online quantum processing with amplitude
  encoding* (2026), [arXiv:2606.18991](https://arxiv.org/abs/2606.18991). It runs
  amplitude encoding online in one pass: at each step the input qubit is reset and
  read directly, and the memory qubits are read through ancillas measured mid-circuit.
  `record_clicks` and `submit_clicks` run the same structure, and the tests take its
  hardware settings: windows of 368 steps that overlap by 50, and ancillas on memory
  qubits 1, 3 and 5.
- **Capacity of a dynamical system.** J. Dambre, D. Verstraeten, B. Schrauwen,
  S. Massar, *Information Processing Capacity of Dynamical Systems*, Sci. Rep. 2, 514
  (2012), [doi:10.1038/srep00514](https://doi.org/10.1038/srep00514). The library takes the
  definition of the information processing capacity and the degree threshold of its
  Supplement for `information_processing_capacity`.
- **Benchmarks for reservoirs.** C. Wringe, M. Trefzer, S. Stepney, *Reservoir Computing
  Benchmarks: A Tutorial Review and Critique*, Int. J. Parallel Emergent Distrib. Syst.
  40 (2025), 313-351, [arXiv:2405.06561](https://arxiv.org/abs/2405.06561). The library
  takes the NARMA recursion, the Mackey-Glass and memory tasks and the normalised error
  `nrmse` from it. Its Sect. 5.7 uses the Santa Fe laser series as a benchmark.
- **The NARMA-10 task.** A. F. Atiya, A. G. Parlos, *New results on recurrent network
  training: unifying the algorithms and accelerating convergence*, IEEE Trans. Neural
  Networks 11 (2000), 697-709, [doi:10.1109/72.846741](https://doi.org/10.1109/72.846741).
  `generate_narma(input_range=(0, 0.5))` gives its NARMA-10.
- **Reservoirs in the NISQ era.** L. Domingo, G. Carlo, F. Borondo, *Optimal quantum
  reservoir computing for the noisy intermediate-scale quantum era*, Phys. Rev. E 106
  (2022), [arXiv:2205.10107](https://arxiv.org/abs/2205.10107). The one-step Trotter
  preset `"ising_one_step"` of `RandomHamiltonian` follows it.
- **Noise as a resource.** L. Domingo, G. Carlo, F. Borondo, *Taking advantage of noise
  in quantum reservoir computing*, Sci. Rep. 13 (2023),
  [arXiv:2301.06814](https://arxiv.org/abs/2301.06814). The `lih_ground_states` dataset
  follows its setting.
- **Krylov complexity of a reservoir.** L. Domingo, F. Borondo, G. Scialchi,
  A. J. Roncaglia, G. G. Carlo, D. A. Wisniacki, *Quantum reservoir complexity by the
  Krylov evolution approach*, Phys. Rev. A 110 (2024),
  [arXiv:2310.00790](https://arxiv.org/abs/2310.00790). It defines the quantity that
  `krylov_complexity` computes.
- **Noise channels and a Hamiltonian preset.** L. Domingo, *Classical and
  quantum reservoir computing: development and applications in machine learning*
  (2023), [arXiv:2310.07455](https://arxiv.org/abs/2310.07455). The library takes the
  Kraus forms of the channels of `Noise(convention="kraus")`, the `"ising"` preset of
  `RandomHamiltonian` and the definition of `direction_accuracy` from it.
- **Diagnosing reservoirs.** L. Domingo, O. Balló-Gimbernat, F. Vilariño, *Diagnosing
  Quantum Reservoirs at Scale Based on Expressivity and Coverage* (2026),
  [arXiv:2607.09445](https://arxiv.org/abs/2607.09445). The library takes the
  order-statistics score, the effective rank, the family `RandomGraphPhases`, and the
  random Fourier series of `generate_fourier_series` and
  `generate_narma(fourier_copies=...)` from it.
- **Expressibility.** S. Sim, P. D. Johnson, A. Aspuru-Guzik, *Expressibility and
  Entangling Capability of Parameterized Quantum Circuits for Hybrid Quantum-Classical
  Algorithms*, Adv. Quantum Technol. 2 (2019),
  [arXiv:1905.10876](https://arxiv.org/abs/1905.10876). It defines the divergence
  that `kl_expressibility` computes.
- **Random circuits and Lorenz curves.** R. O. Vallejos, F. de Melo, G. G. Carlo, *The principle of
  majorization: application to random quantum circuits*, Phys. Rev. A 104 (2021),
  [arXiv:2102.09999](https://arxiv.org/abs/2102.09999). The library takes the circuit
  presets G1, G2, G3 and MG of `RandomGates`, the diagonal families D2, D3 and Dn of
  `RandomPhases`, and the fluctuation measure of `majorization` from it.
- **Level spacings.** Y. Y. Atas, E. Bogomolny, O. Giraud, G. Roux, *Distribution of the
  Ratio of Consecutive Level Spacings in Random Matrix Ensembles*, Phys. Rev. Lett. 110
  (2013), [arXiv:1212.5611](https://arxiv.org/abs/1212.5611). `level_spacing_ratio` uses
  its ratio and its reference values.
- **Resolvable capacity under sampling noise.** F. Hu, G. Angelatos, S. A. Khan,
  M. Vives, E. Türeci, L. Bello, G. E. Rowlands, G. J. Ribeill, H. E. Türeci,
  *Tackling Sampling Noise in Physical Systems for Machine Learning Applications:
  Fundamental Limits and Eigentasks*, Phys. Rev. X 13 (2023),
  [arXiv:2307.16083](https://arxiv.org/abs/2307.16083). `effective_rank(features,
  shots=...)` returns its resolvable capacity.
- **Fourier view of extreme learning machines.** W. Xiong, G. Facelli, M. Sahebi,
  O. Agnel, T. Chotibut, S. Thanasilp, Z. Holmes, *On Fundamental Aspects of Quantum
  Extreme Learning Machines*, Quantum Mach. Intell. 7 (2025),
  [arXiv:2312.15124](https://arxiv.org/abs/2312.15124). The library takes the Fourier
  energy of `fourier_energy` and the random-rotation reservoir `RandomRotations` from it.
- **Exponential data encoding.** S. Shin, Y. S. Teo, H. Jeong, *Exponential Data
  Encoding for Quantum Supervised Learning*, Phys. Rev. A 107 (2023),
  [arXiv:2206.12105](https://arxiv.org/abs/2206.12105). It gives the frequencies of the
  copies of `ExponentialEncoding`.
- **Quenched feature maps.** A. Simen et al., *Quenched Quantum Feature Maps* (2025),
  [arXiv:2508.20975](https://arxiv.org/abs/2508.20975). `FieldEncoding` with `axis="Z"`
  and an `"X"` term is its feature map.
- **Next-generation reservoir computing.** D. J. Gauthier, E. Bollt, A. Griffith,
  W. A. S. Barbosa, *Next generation reservoir computing*, Nat. Commun. 12 (2021),
  [arXiv:2106.07688](https://arxiv.org/abs/2106.07688). `generate_lorenz63` follows its
  Lorenz-63 setting.
- **Containment of window reservoirs.** W. Xia, S. Cao, X. Qiu, X. Li, *Quantum Magic and
  Non-Commutativity as Computational Resources in Quantum Reservoir Computing* (2026),
  [arXiv:2607.12035](https://arxiv.org/abs/2607.12035). `ContainmentKernelRegressor`
  uses the kernel of its Theorem 2.
- **Fair classical baselines.** T. Pandey, *When Classical Baselines Are Tuned as
  Carefully as the Quantum Model, Does Quantum Reservoir Computing Still Win?* (2026),
  [arXiv:2607.09905](https://arxiv.org/abs/2607.09905). `BenchmarkResult.bootstrap_interval`
  follows its Sect. 4.2.
- **Sequence benchmarks.** Y. Bendi-Ouis, R. de Coudenhove, X. Hinaut, *CogScale:
  Scalable Benchmark for Sequence Processing* (2026),
  [arXiv:2605.19758](https://arxiv.org/abs/2605.19758). The LSTM and transformer
  baselines of `sequence_baseline` follow its Sect. 4.
- **Native gates for random unitaries.** B. Kraus, J. I. Cirac, *Optimal creation of
  entanglement using a two-qubit gate*, Phys. Rev. A 63 (2001),
  [arXiv:quant-ph/0011050](https://arxiv.org/abs/quant-ph/0011050); F. Vatan, C. Williams,
  *Optimal quantum circuits for general two-qubit gates*, Phys. Rev. A 69 (2004),
  [arXiv:quant-ph/0308006](https://arxiv.org/abs/quant-ph/0308006); J. Welch,
  D. Greenbaum, S. Mostame, A. Aspuru-Guzik, *Efficient quantum circuits for diagonal
  unitaries without ancillas*, New J. Phys. 16 (2014),
  [arXiv:1306.3991](https://arxiv.org/abs/1306.3991). The first two give the
  decomposition of a two-qubit unitary into native gates, and the third the
  Walsh-function circuit of a diagonal unitary.

## Orthogonal networks

These papers cover the orthogonal networks of `eigenkit.orthogonal`.

- **The pyramid layer.** J. Landman, N. Mathur, Y. Y. Li, M. Strahm, S. Kazdaghli,
  A. Prakash, I. Kerenidis, *Quantum Methods for Neural Networks and Application to
  Medical Image Classification*, Quantum 6, 881 (2022),
  [arXiv:2212.07389](https://arxiv.org/abs/2212.07389). It introduces the quantum
  orthogonal layer with the pyramid layout, and the final Z gate for determinant -1.
- **The butterfly and X layouts.** E. A. Cherrat, I. Kerenidis, N. Mathur,
  J. Landman, M. Strahm, Y. Y. Li, *Quantum Vision Transformers*, Quantum 8, 1265
  (2024), [arXiv:2209.08167](https://arxiv.org/abs/2209.08167). It defines the RBS gate
  (Eq. 1), the three layouts (Table 1, Figs. 7-9) and the three loaders (Fig. 14).
- **The unary loader.** S. Johri, S. Debnath, A. Mocherla, A. Singk, A. Prakash,
  J. Kim, I. Kerenidis, *Nearest centroid classification on a trapped ion quantum
  computer*, npj Quantum Information 7, 122 (2021).
- **Unitary networks from rotations.** L. Jing, Y. Shen, T. Dubček, J. Peurifoy,
  S. Skirlo, Y. LeCun, M. Tegmark, M. Soljačić, *Tunable Efficient Unitary Neural
  Networks (EUNN) and their application to RNNs*, ICML (2017),
  [arXiv:1612.05231](https://arxiv.org/abs/1612.05231).
- **The certificate.** Y. Tsuzuku, I. Sato, M. Sugiyama, *Lipschitz-Margin Training:
  Scalable Certification of Perturbation Invariance for Deep Neural Networks*, NeurIPS
  (2018), [arXiv:1802.04034](https://arxiv.org/abs/1802.04034); S. Singla, S. Singla,
  S. Feizi, *Improved Deterministic l2 Robustness on CIFAR-10 and CIFAR-100*, ICLR
  (2022), [arXiv:2108.04062](https://arxiv.org/abs/2108.04062), which defines the
  last-layer normalisation of `LLNHead`.
- **The activation.** C. Anil, J. Lucas, R. Grosse, *Sorting Out Lipschitz Function
  Approximation*, ICML (2019), [arXiv:1811.05381](https://arxiv.org/abs/1811.05381).
  It introduces GroupSort, the `"adjacent"` pairing of `MaxMin`.
- **Block reflector orthogonal layers.** B.-H. Lai, P.-H. Huang, B.-H. Kung,
  S.-T. Chen, *Enhancing Certified Robustness via Block Reflector Orthogonal Layers
  and Logit Annealing Loss*, ICML (2025),
  [arXiv:2505.15174](https://arxiv.org/abs/2505.15174). BRONet uses the `"halves"`
  pairing of `MaxMin` and an LLN head.
- **Orthogonal fine-tuning.** W. Liu, Z. Qiu et al., *Parameter-Efficient Orthogonal
  Finetuning via Butterfly Factorization*, ICLR (2024),
  [arXiv:2311.06243](https://arxiv.org/abs/2311.06243); X. Ma et al., *Parameter
  Efficient Quasi-Orthogonal Fine-Tuning via Givens Rotation*, ICML (2024),
  [arXiv:2404.04316](https://arxiv.org/abs/2404.04316).
- **Certified fine-tuning with butterfly adapters.** O. Tsurkan, L. Domingo,
  V. Orlova, A. Sagingalieva, I. Zalaudek, R. D. Caposiena Caro, *Quantum-inspired
  orthogonal adapters for certifiably robust medical image classification* (2026),
  [arXiv:2611.18775](https://arxiv.org/abs/2611.18775). It shows that a butterfly
  adapter keeps the Lipschitz bound, and with it the certified radius, of the
  network it adapts, while LoRA and full fine-tuning do not. The two certified
  examples follow it.

## Cross-cutting foundations

These papers are used across several pages.

- **Data re-uploading.** A. Pérez-Salinas et al., *Data re-uploading for a universal
  quantum classifier* (2020), [arXiv:1907.02085](https://arxiv.org/abs/1907.02085). This
  paper is the basis of the `Reupload` layer.
- **Dicke states.** A. Bärtschi, S. Eidenbenz, *Deterministic Preparation of Dicke
  States* (2019), [arXiv:1904.07358](https://arxiv.org/abs/1904.07358). It gives the
  circuit that the `DickeState` block builds.
- **Gradients by parameter shift.** K. Mitarai et al., *Quantum circuit learning* (2018),
  [arXiv:1803.00745](https://arxiv.org/abs/1803.00745); M. Schuld et al., *Evaluating
  analytic gradients on quantum hardware* (2019),
  [arXiv:1811.11184](https://arxiv.org/abs/1811.11184). These papers give the gradient
  method used when a backend has no native automatic differentiation.
