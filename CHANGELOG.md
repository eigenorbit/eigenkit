# Changelog

<!-- version list -->

## v1.5.0 (2026-12-23)

### Features

- **backends**: Run CPHASE on Braket and IQM
  ([#114](https://github.com/eigenorbit/eigenkit/pull/114),
  [`5aa53d9`](https://github.com/eigenorbit/eigenkit/commit/5aa53d9048238acbb5e7a0fb05c98f46643f7884))

- **blocks**: Add a Dicke state preparation block
  ([#131](https://github.com/eigenorbit/eigenkit/pull/131),
  [`a0aface`](https://github.com/eigenorbit/eigenkit/commit/a0afacef203de58d01d682ded4864f9ca91b13a0))

- **builder**: Add derived gates, measure, reset, barrier, unitary
  ([#105](https://github.com/eigenorbit/eigenkit/pull/105),
  [`0ff8663`](https://github.com/eigenorbit/eigenkit/commit/0ff8663ede40ccac0569b38fc8a906b5ec455f43))

- **interop**: Read OpenQASM 2.0 circuits ([#107](https://github.com/eigenorbit/eigenkit/pull/107),
  [`042663b`](https://github.com/eigenorbit/eigenkit/commit/042663becd0031c132051c3d90db1d49b95a05ac))

- **interop**: Read Qiskit circuits ([#110](https://github.com/eigenorbit/eigenkit/pull/110),
  [`110adad`](https://github.com/eigenorbit/eigenkit/commit/110adad659966d8096447b7abfb84cccce39cdca))

- **interop**: Write a converted circuit as eigenkit source
  ([#112](https://github.com/eigenorbit/eigenkit/pull/112),
  [`616bf1e`](https://github.com/eigenorbit/eigenkit/commit/616bf1edd93679a1ac9161c591bc7bffcb6f1cda))

- **tensorcircuit**: Run every gate except AmplitudeEncoding
  ([#98](https://github.com/eigenorbit/eigenkit/pull/98),
  [`147bd2a`](https://github.com/eigenorbit/eigenkit/commit/147bd2a7989f2a0d1669ae2e0570597389fa9444))

### Bug Fixes

- **benchmark**: Load joblib checkpoints only with trusted=True
  ([#97](https://github.com/eigenorbit/eigenkit/pull/97),
  [`98f6dbe`](https://github.com/eigenorbit/eigenkit/commit/98f6dbea8d1d26d3018a1a24cdfe930ae76f5464))

- **deps**: Replace the vulnerable orjson in the lockfile with meteorjson
  ([#123](https://github.com/eigenorbit/eigenkit/pull/123),
  [`c3dabde`](https://github.com/eigenorbit/eigenkit/commit/c3dabde4ec80680854bddc9cef49e63c31b8412a))

- **deps**: Require eigenorbit-router-client 0.4.1 in the router extra
  ([#113](https://github.com/eigenorbit/eigenkit/pull/113),
  [`e806a2f`](https://github.com/eigenorbit/eigenkit/commit/e806a2f62e3de54cf3bc39023c6a42d86fae7e76))

- **qml**: Fit the reservoir classifier without the scikit-learn 1.10 deprecation warning
  ([#121](https://github.com/eigenorbit/eigenkit/pull/121),
  [`d8acd6b`](https://github.com/eigenorbit/eigenkit/commit/d8acd6b1cc97a3790929956b9a1b4dadbc593403))

- **torch**: Weight epoch losses by batch size
  ([#109](https://github.com/eigenorbit/eigenkit/pull/109),
  [`8a0d4e6`](https://github.com/eigenorbit/eigenkit/commit/8a0d4e6156bdb703e4fb9f10ce2d7e964fca25d2))

### Performance Improvements

- **numpy**: Avoid the slow large product of Accelerate on big states
  ([#104](https://github.com/eigenorbit/eigenkit/pull/104),
  [`29ca00e`](https://github.com/eigenorbit/eigenkit/commit/29ca00ec136b02cd131f3ff861fdb2219891db08))

### Documentation

- **qpu**: Describe EigenOrbit Router and point notebooks to it
  ([#108](https://github.com/eigenorbit/eigenkit/pull/108),
  [`c8e2c2f`](https://github.com/eigenorbit/eigenkit/commit/c8e2c2f26d7b38e471c80c60caaa9c15e9ce0d50))

- **reservoir**: Cite Mujal et al. and Franceschetto et al.
  ([#103](https://github.com/eigenorbit/eigenkit/pull/103),
  [`9959f5e`](https://github.com/eigenorbit/eigenkit/commit/9959f5ee69ef502c153a8bc86937395dcd3b548c))

### Continuous Integration

- Let a copy of the repository test on its own runners
  ([#116](https://github.com/eigenorbit/eigenkit/pull/116),
  [`36176f3`](https://github.com/eigenorbit/eigenkit/commit/36176f36c003ded3b9ff35ca70f0e8560fa0c919))

- **release**: List the candidates' changes in a full release's notes
  ([#94](https://github.com/eigenorbit/eigenkit/pull/94),
  [`b4ae800`](https://github.com/eigenorbit/eigenkit/commit/b4ae8004943afe96d768d5bddfecaa63b6f11919))

### Testing

- **reservoir**: Skip the hosted-series test without reference data
  ([#99](https://github.com/eigenorbit/eigenkit/pull/99),
  [`11d9d30`](https://github.com/eigenorbit/eigenkit/commit/11d9d30f8981c54e6191fa508f21145fb47fffec))

### Chores

- **deps**: Bump cirq-core, ruff, import-linter, tqdm, mkdocs-material and two actions
  ([#132](https://github.com/eigenorbit/eigenkit/pull/132),
  [`eaead8f`](https://github.com/eigenorbit/eigenkit/commit/eaead8f4b3130067841d802114732b675a213e4d))

- **deps**: Bump filelock from 4.2.6 to 4.3.0
  ([#95](https://github.com/eigenorbit/eigenkit/pull/95),
  [`3654c0d`](https://github.com/eigenorbit/eigenkit/commit/3654c0d1a269d447b1fd103a59510478f5971ece))

- **deps**: Bump numpy, perceval-quandela and eigenorbit-router-client
  ([#106](https://github.com/eigenorbit/eigenkit/pull/106),
  [`429572f`](https://github.com/eigenorbit/eigenkit/commit/429572f23e4c2b91ef5f7c43716d35d13571b4b5))


## v1.4.0 (2026-12-02)

### Features

- **photonics**: Send a batch to Quandela Cloud as one job
  ([#91](https://github.com/eigenorbit/eigenkit/pull/91),
  [`13a153b`](https://github.com/eigenorbit/eigenkit/commit/13a153befe43674e453f353c722bcd45541bd3eb))

- **qsim**: Run ControlledQubitUnitary ([#84](https://github.com/eigenorbit/eigenkit/pull/84),
  [`b8eeb74`](https://github.com/eigenorbit/eigenkit/commit/b8eeb74e36d28bca268bc75d3adc8faa381a5883))

### Continuous Integration

- Pin actions to commit SHAs and scope the release token
  ([#92](https://github.com/eigenorbit/eigenkit/pull/92),
  [`a43afe5`](https://github.com/eigenorbit/eigenkit/commit/a43afe59a1b203c6fd45395487b10c95a4e29278))

### Chores

- **deps**: Bump amazon-braket-sdk, certifi, mkdocs-material and tensorcircuit-ng
  ([#90](https://github.com/eigenorbit/eigenkit/pull/90),
  [`c1f3067`](https://github.com/eigenorbit/eigenkit/commit/c1f3067a33ce9c30b8081d5d0ead4d6da89993a8))


## v1.4.0-rc.2 (2026-12-01)

### Features

- Name the provider and list alternatives for unsupported gates
  ([#85](https://github.com/eigenorbit/eigenkit/pull/85),
  [`d4d9dbe`](https://github.com/eigenorbit/eigenkit/commit/d4d9dbe63ffca7a871d68474c6fa71ae93a92aa7))

- **reservoir**: Quantum reservoir computing with weak readout, device runs and channel diagnostics
  ([#83](https://github.com/eigenorbit/eigenkit/pull/83),
  [`44681ce`](https://github.com/eigenorbit/eigenkit/commit/44681ce2aef1b95f3e29a660d23200d55241dd6a))

### Continuous Integration

- **release**: Add first-time contributors and the compare link to the release notes
  ([#82](https://github.com/eigenorbit/eigenkit/pull/82),
  [`0c1e70c`](https://github.com/eigenorbit/eigenkit/commit/0c1e70cb091c58acfa158e2d7ee2a971b10efdba))

### Chores

- **deps**: Bump ruff, jax, cudaq, import-linter, setup-uv and python-coverage-comment-action
  ([#81](https://github.com/eigenorbit/eigenkit/pull/81),
  [`2925765`](https://github.com/eigenorbit/eigenkit/commit/29257650b203e264ff98f1ada068fd83b57d8371))


## v1.4.0-rc.1 (2026-11-24)

### Features

- **photonics**: Wire codec, Quandela job helpers, batched reservoir
  ([#73](https://github.com/eigenorbit/eigenkit/pull/73),
  [`b6d0c73`](https://github.com/eigenorbit/eigenkit/commit/b6d0c732ec2f2dcf2b9054bfaa71dcc909f5a642))


## v1.3.0 (2026-11-18)

### Features

- Load .eigenkit bundles without pickle ([#41](https://github.com/eigenorbit/eigenkit/pull/41),
  [`43e2f3a`](https://github.com/eigenorbit/eigenkit/commit/43e2f3a62578edfe1834c32a78a9725050c3a6be))

### Bug Fixes

- **datasets**: Verify downloads against certifi's CA certificates too
  ([#60](https://github.com/eigenorbit/eigenkit/pull/60),
  [`786fd5d`](https://github.com/eigenorbit/eigenkit/commit/786fd5d32e0ae07a25afe4c056e8ffc1b92a37c3))

### Documentation

- Add CI and arXiv badges to the README ([#51](https://github.com/eigenorbit/eigenkit/pull/51),
  [`a07c6da`](https://github.com/eigenorbit/eigenkit/commit/a07c6da2b41fa8558d71e932cd1a5129005c7f42))

- Add the orthogonal-network examples and cite the adapters paper
  ([#71](https://github.com/eigenorbit/eigenkit/pull/71),
  [`e60ba46`](https://github.com/eigenorbit/eigenkit/commit/e60ba46a843e22f7118396e14ef9c8425d9713e7))

- Count visits with Cloudflare Web Analytics ([#65](https://github.com/eigenorbit/eigenkit/pull/65),
  [`e2d8279`](https://github.com/eigenorbit/eigenkit/commit/e2d8279bf615cb5fcb7fbe7d3e831e7b7ebb077e))

- Describe API pages in their titles and link the Library
  ([#66](https://github.com/eigenorbit/eigenkit/pull/66),
  [`8f43aff`](https://github.com/eigenorbit/eigenkit/commit/8f43affd0bf9438114ab696cece0899b0c84dab1))

- Describe the library for Context7 and add it to Use with AI
  ([#52](https://github.com/eigenorbit/eigenkit/pull/52),
  [`9b1c2d9`](https://github.com/eigenorbit/eigenkit/commit/9b1c2d993aedd18525802299f4dfa0872d869fd5))

- Open the example notebooks in Google Colab ([#54](https://github.com/eigenorbit/eigenkit/pull/54),
  [`3733e24`](https://github.com/eigenorbit/eigenkit/commit/3733e2452125ef647697a906bcb136c066919989))

- Publish the Context7 claim key on the docs site
  ([#57](https://github.com/eigenorbit/eigenkit/pull/57),
  [`d55f3fc`](https://github.com/eigenorbit/eigenkit/commit/d55f3fc5cb550dbf0c4dfe213e426d301d060bbb))

- Send questions to GitHub Discussions and announce releases there
  ([#53](https://github.com/eigenorbit/eigenkit/pull/53),
  [`4c8fed8`](https://github.com/eigenorbit/eigenkit/commit/4c8fed8af6c21b1bc55f48df4fec7f0fe7c0e782))

### Continuous Integration

- Run the test suite on Windows ([#61](https://github.com/eigenorbit/eigenkit/pull/61),
  [`4e2470d`](https://github.com/eigenorbit/eigenkit/commit/4e2470d84c40125873947483fecbfaec27c08fa5))

- Skip the test jobs on documentation-only pull requests
  ([#58](https://github.com/eigenorbit/eigenkit/pull/58),
  [`89832fe`](https://github.com/eigenorbit/eigenkit/commit/89832fe7c28dea3a89f1133d11fb16ad29930822))

- Store main's coverage so pull requests compare against it
  ([#44](https://github.com/eigenorbit/eigenkit/pull/44),
  [`f2e6d87`](https://github.com/eigenorbit/eigenkit/commit/f2e6d87673a53691874710920a74618f8775464c))

### Chores

- Add the Context7 claim key to context7.json
  ([#56](https://github.com/eigenorbit/eigenkit/pull/56),
  [`2b78533`](https://github.com/eigenorbit/eigenkit/commit/2b78533ecde7d31da934763d7f2109742a01dc9a))

- **deps**: Bump pyscf, ruff, import-linter and mkdocs-material
  ([#50](https://github.com/eigenorbit/eigenkit/pull/50),
  [`344f629`](https://github.com/eigenorbit/eigenkit/commit/344f62984c4143aaef5717981c661085a1e0e56a))

- **deps**: Bump ruff, amazon-braket-sdk and python-coverage-comment-action
  ([#70](https://github.com/eigenorbit/eigenkit/pull/70),
  [`3a5687b`](https://github.com/eigenorbit/eigenkit/commit/3a5687bd1aaa39fb99721994ab1ae3c85ef335ba))

- **deps**: Bump soupsieve to 4.1 and opentelemetry-api to 1.45.2
  ([#64](https://github.com/eigenorbit/eigenkit/pull/64),
  [`d1f5772`](https://github.com/eigenorbit/eigenkit/commit/d1f5772ee690108a40ece3d39cc5ef6178aa20e4))


## v1.2.2 (2026-11-09)

### Bug Fixes

- Cap qiskit below 3 on Python 3.14 ([#40](https://github.com/eigenorbit/eigenkit/pull/40),
  [`80bfdee`](https://github.com/eigenorbit/eigenkit/commit/80bfdeef849cd41a58d21a88237d37c8035b0d91))

### Documentation

- Cite the eigenkit paper on arXiv ([#42](https://github.com/eigenorbit/eigenkit/pull/42),
  [`c45b6bf`](https://github.com/eigenorbit/eigenkit/commit/c45b6bf9e845dcd8f355cd9efecc035be2b6dd01))

### Continuous Integration

- Run the test suite in parallel with pytest-xdist
  ([#43](https://github.com/eigenorbit/eigenkit/pull/43),
  [`059ac37`](https://github.com/eigenorbit/eigenkit/commit/059ac376513f3eb15fa827a4a983e4d559477e49))


## v1.2.1 (2026-11-05)

### Bug Fixes

- Require eigenorbit-router-client 0.2 in the router extra
  ([#38](https://github.com/eigenorbit/eigenkit/pull/38),
  [`bc0eb8e`](https://github.com/eigenorbit/eigenkit/commit/bc0eb8e955c6d7fc1260c16fd7953a30c5207649))

### Chores

- **release**: Order changelog sections by importance
  ([#37](https://github.com/eigenorbit/eigenkit/pull/37),
  [`a35c5ff`](https://github.com/eigenorbit/eigenkit/commit/a35c5ff4f6730f0be4a45cb7b0fc647cd3b3719d))


## v1.2.0 (2026-11-05)

### Features

- Add eigenkit.orthogonal (orthogonal networks, certified robustness, OrthogonalQNN)
  ([#32](https://github.com/eigenorbit/eigenkit/pull/32),
  [`a4bca92`](https://github.com/eigenorbit/eigenkit/commit/a4bca921bf9dd5a796dfe5488b632bfeabbd7781))

- Pass primitive options to the Qiskit Runtime primitives
  ([#31](https://github.com/eigenorbit/eigenkit/pull/31),
  [`65164a3`](https://github.com/eigenorbit/eigenkit/commit/65164a3ea09e57e0519a6c93e0737ea09ee1cd4f))

### Bug Fixes

- **orthogonal**: Exact certificate distances, single adapter names
  ([#34](https://github.com/eigenorbit/eigenkit/pull/34),
  [`8d617a2`](https://github.com/eigenorbit/eigenkit/commit/8d617a212b699c76caa5a93ae15cb89bb019b900))

### Documentation

- Write formulas in MathJax ([#35](https://github.com/eigenorbit/eigenkit/pull/35),
  [`f0275ea`](https://github.com/eigenorbit/eigenkit/commit/f0275ea2c30a221f7a05963b5c5f579322b3ecab))

### Continuous Integration

- Publish a docs preview for each pull request
  ([#33](https://github.com/eigenorbit/eigenkit/pull/33),
  [`a2ff611`](https://github.com/eigenorbit/eigenkit/commit/a2ff6115e8ae53c68bbd52b6e718a8bd3b2de32c))

- **deps**: Bump astral-sh/setup-uv from 10.3.2 to 10.3.3
  ([#23](https://github.com/eigenorbit/eigenkit/pull/23),
  [`bf13039`](https://github.com/eigenorbit/eigenkit/commit/bf130392e056fdc3e98b51c36e6867e87088b162))

### Chores

- **deps**: Bump amazon-braket-sdk, pytest and jax
  ([#36](https://github.com/eigenorbit/eigenkit/pull/36),
  [`54a9e34`](https://github.com/eigenorbit/eigenkit/commit/54a9e3467883456ff171ad4992f0b206abcc6fe1))

- **deps**: Bump vulnerable locked dependencies
  ([#27](https://github.com/eigenorbit/eigenkit/pull/27),
  [`8bf972b`](https://github.com/eigenorbit/eigenkit/commit/8bf972b978f2656ee0f64e75715ed0238d42b0bb))


## v1.1.0 (2026-10-19)

### Features

- Add the router provider for eigenorbit-router-client
  ([#18](https://github.com/eigenorbit/eigenkit/pull/18),
  [`80a2b10`](https://github.com/eigenorbit/eigenkit/commit/80a2b105129498c1ca756a8e5c4931a33656a2e4))

### Documentation

- Add the Qiskit Ecosystem badge ([#19](https://github.com/eigenorbit/eigenkit/pull/19),
  [`091edeb`](https://github.com/eigenorbit/eigenkit/commit/091edebc4ac3d0855eb1988ab8e1bcf7a62b96a8))


## v1.0.1 (2026-10-13)

### Bug Fixes

- Install cuda-quantum on Apple Silicon from a uv lock
  ([#16](https://github.com/eigenorbit/eigenkit/pull/16),
  [`44a826a`](https://github.com/eigenorbit/eigenkit/commit/44a826ad08ec55ecd15ed097187817d66414eb95))

- List the pennylane provider only when PennyLane is installed
  ([#14](https://github.com/eigenorbit/eigenkit/pull/14),
  [`6ff13ac`](https://github.com/eigenorbit/eigenkit/commit/6ff13ac150a7db59f31d4126f2517fc78575820a))

### Documentation

- Add link previews, structured data and robots.txt
  ([#17](https://github.com/eigenorbit/eigenkit/pull/17),
  [`63c17be`](https://github.com/eigenorbit/eigenkit/commit/63c17be38e8a97d3a918c91b7f21feb45531a07c))

- Describe eigenkit as an open-source Python library
  ([#15](https://github.com/eigenorbit/eigenkit/pull/15),
  [`898e48d`](https://github.com/eigenorbit/eigenkit/commit/898e48d64bf06e8fd77ebe3b885718bca90c04e1))

- Tidy the 1.0.0 changelog entry ([#13](https://github.com/eigenorbit/eigenkit/pull/13),
  [`007f2fd`](https://github.com/eigenorbit/eigenkit/commit/007f2fd24c0a0ab2e708c0759d48f7557e4d96b5))

### Continuous Integration

- **deps**: Bump astral-sh/setup-uv from 10.2.0 to 10.3.0
  ([#2](https://github.com/eigenorbit/eigenkit/pull/2),
  [`498700e`](https://github.com/eigenorbit/eigenkit/commit/498700e5817cefc87ee2a660e41c0aa94c3de4cd))


## v1.0.0 (2026-10-13)

### Features

- eigenkit 1.0.0 ([#1](https://github.com/eigenorbit/eigenkit/pull/1),
  [`babce1f`](https://github.com/eigenorbit/eigenkit/commit/babce1fa8c8fffe9c3894dbd4d24b3d13870ba25))
