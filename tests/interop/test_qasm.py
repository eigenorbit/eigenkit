"""Reading OpenQASM 2.0. None of these tests needs Qiskit: the reader is plain
Python, and the numpy simulator says what the circuit does."""

from __future__ import annotations

import math

import numpy as np
import pytest

from eigenkit.core.builder import CircuitBuilder
from eigenkit.core.circuit import Circuit
from eigenkit.interop import ConversionError, from_qasm
from eigenkit.interop._library import PRELUDE, STANDARD, Library
from eigenkit.interop._qasm import parse_gate


HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'


def state(spec) -> np.ndarray:
    return Circuit(spec).statevector(np.zeros(0))


def gates(spec) -> list[tuple]:
    return [(gate.name, gate.qubits) for gate in spec.gates]


class TestPrograms:
    def test_a_bell_pair(self):
        spec = from_qasm(HEADER + "qreg q[2];\nh q[0];\ncx q[0], q[1];\n")
        assert gates(spec) == [("H", (0,)), ("CNOT", (0, 1))]
        np.testing.assert_allclose(
            state(spec), [1 / math.sqrt(2), 0, 0, 1 / math.sqrt(2)]
        )

    def test_the_registers_follow_one_another(self):
        spec = from_qasm(HEADER + "qreg a[2];\nqreg b[3];\nx b[1];\ncx a[1], b[2];\n")
        assert spec.n_qubits == 5
        assert gates(spec) == [("X", (3,)), ("CNOT", (1, 4))]

    def test_a_whole_register_stands_for_each_of_its_qubits(self):
        spec = from_qasm(HEADER + "qreg a[2];\nqreg b[2];\nh a;\ncx a, b;\ncx a[0], b;\n")
        assert gates(spec) == [
            ("H", (0,)),
            ("H", (1,)),
            ("CNOT", (0, 2)),
            ("CNOT", (1, 3)),
            ("CNOT", (0, 2)),
            ("CNOT", (0, 3)),
        ]

    def test_the_two_gates_of_the_language_need_no_include(self):
        spec = from_qasm(
            "OPENQASM 2.0;\nqreg q[2];\nU(pi/2, 0, pi) q[0];\nCX q[0], q[1];\n"
        )
        np.testing.assert_allclose(
            state(spec), [1 / math.sqrt(2), 0, 0, 1 / math.sqrt(2)], atol=1e-12
        )

    def test_comments_and_line_breaks_are_free(self):
        spec = from_qasm(
            '// a Bell pair\nOPENQASM 2.0; include "qelib1.inc";\n'
            "qreg q[2]; /* two\n qubits */ h q[0]; cx q[0],\n q[1]; // done\n"
        )
        assert gates(spec) == [("H", (0,)), ("CNOT", (0, 1))]

    def test_the_circuit_has_no_weights_and_no_inputs(self):
        spec = from_qasm(HEADER + "qreg q[1];\nrx(0.3) q[0];\n")
        assert (spec.n_weights, spec.n_inputs) == (0, 0)


class TestAngles:
    @pytest.mark.parametrize(
        "text, value",
        [
            ("pi/2", math.pi / 2),
            ("-pi/4", -math.pi / 4),
            ("3*pi/8", 3 * math.pi / 8),
            ("0.25", 0.25),
            ("1e-3", 1e-3),
            (".5", 0.5),
            ("2^3", 8.0),
            ("-2^2", -4.0),
            ("2^-1", 0.5),
            ("1 - 2 - 3", -4.0),
            ("1 - (2 - 3)", 2.0),
            ("8 / 4 / 2", 1.0),
            ("2 * (1 + 3)", 8.0),
            ("sin(pi/2) + cos(0)", 2.0),
            ("sqrt(4) * ln(exp(1))", 2.0),
            ("tan(pi/4)", math.tan(math.pi / 4)),
            ("+1", 1.0),
        ],
    )
    def test_an_expression_has_its_value(self, text, value):
        spec = from_qasm(HEADER + f"qreg q[1];\nrx({text}) q[0];\n")
        assert spec.gates[0].params[0].value == pytest.approx(value, abs=1e-15)

    def test_a_definition_computes_with_its_parameters(self):
        spec = from_qasm(
            HEADER
            + "gate half(theta, phi) a { rz(theta/2 + phi) a; }\n"
            + "qreg q[1];\nhalf(1.0, 0.25) q[0];\n"
        )
        assert spec.gates[0].params[0].value == 0.75

    def test_a_name_that_is_no_parameter_is_an_error(self):
        with pytest.raises(ConversionError, match="line 3: 'theta' is not a parameter"):
            from_qasm(HEADER + "qreg q[1]; rx(theta) q[0];\n")


class TestDefinitions:
    SOURCE = (
        HEADER
        + "gate inner(t) a, b { cx a, b; rz(t) b; cx a, b; }\n"
        + "gate outer(t) a, b, c { inner(t) a, b; inner(-t) c, a; h b; }\n"
        + "qreg q[3];\nouter(0.5) q[2], q[0], q[1];\n"
    )

    def test_a_definition_is_expanded_on_the_qubits_of_the_call(self):
        spec = from_qasm(self.SOURCE)
        assert gates(spec) == [
            ("CNOT", (2, 0)),
            ("RZ", (0,)),
            ("CNOT", (2, 0)),
            ("CNOT", (1, 2)),
            ("RZ", (2,)),
            ("CNOT", (1, 2)),
            ("H", (0,)),
        ]
        assert [g.params[0].value for g in spec.gates if g.params] == [0.5, -0.5]

    def test_a_definition_can_have_no_gates(self):
        spec = from_qasm(
            HEADER + "gate nothing a { }\nqreg q[1];\nnothing q[0];\nx q[0];\n"
        )
        assert gates(spec) == [("X", (0,))]

    def test_a_definition_takes_the_place_of_a_standard_gate(self):
        spec = from_qasm(
            "OPENQASM 2.0;\ngate h a { U(0, 0, pi) a; }\nqreg q[1];\nh q[0];\n"
        )
        assert [name for name, _ in gates(spec)] == ["PhaseShift", "RY", "PhaseShift"]


class TestAGateOfTheSourceAndAStandardGateOfItsName:
    """A source may define a gate under a name that the standard set has. Its
    calls of that name mean its gate; the standard gates built from others do
    not change."""

    def test_a_gate_named_h_does_not_change_csx(self):
        plain = HEADER + "qreg q[2];\nx q[0];\ncsx q[0], q[1];\n"
        own_h = HEADER + "gate h a { x a; }\nqreg q[2];\nx q[0];\ncsx q[0], q[1];\n"
        assert from_qasm(own_h) == from_qasm(plain)

    def test_a_call_of_the_name_means_the_gate_of_the_source(self):
        spec = from_qasm(HEADER + "gate h a { x a; }\nqreg q[1];\nh q[0];\n")
        assert gates(spec) == [("X", (0,))]

    @pytest.mark.parametrize("definition_first", [True, False])
    def test_a_gate_named_cp_does_not_change_cu1(self, definition_first):
        definition = "gate cp(x) a, b { cx a, b; rx(x) b; }\n"
        use = "cu1(0.3) q[0], q[1];\n"
        parts = (
            (definition, "qreg q[2];\nh q;\n", use)
            if definition_first
            else ("qreg q[2];\nh q;\n", use, definition)
        )
        plain = HEADER + "qreg q[2];\nh q;\n" + use
        assert from_qasm(HEADER + "".join(parts)) == from_qasm(plain)

    def test_both_gates_named_cp_can_be_used(self):
        spec = from_qasm(
            HEADER + "gate cp(x) a, b { cx a, b; rx(x) b; }\nqreg q[2];\n"
            "cp(0.5) q[0], q[1];\ncu1(0.3) q[0], q[1];\n"
        )
        assert [name for name, _ in gates(spec)] == [
            "CNOT", "RX", "PhaseShift", "CNOT", "PhaseShift", "CNOT", "PhaseShift",
        ]  # fmt: skip


class TestMeasurements:
    def test_the_measurements_at_the_end_are_left_out(self):
        spec = from_qasm(
            HEADER + "qreg q[2];\ncreg c[2];\nh q[0];\ncx q[0], q[1];\nmeasure q -> c;\n"
        )
        assert gates(spec) == [("H", (0,)), ("CNOT", (0, 1))]

    def test_a_barrier_before_the_last_measurements_does_not_keep_them(self):
        spec = from_qasm(
            HEADER + "qreg q[2];\ncreg c[2];\nh q[0];\nmeasure q[0] -> c[0];\n"
            "barrier q;\nmeasure q[1] -> c[1];\n"
        )
        assert gates(spec) == [("H", (0,))]

    def test_a_measurement_in_the_middle_is_kept(self):
        spec = from_qasm(
            HEADER + "qreg q[2];\ncreg c[2];\nh q[0];\nmeasure q[0] -> c[1];\n"
            "cx q[0], q[1];\nmeasure q[1] -> c[0];\n"
        )
        # The circuit is then read through its classical bits, so the last
        # measurement stays too.
        assert gates(spec) == [
            ("H", (0,)),
            ("Measure", (0,)),
            ("CNOT", (0, 1)),
            ("Measure", (1,)),
        ]
        assert [g.data for g in spec.gates if g.name == "Measure"] == [(1,), (0,)]

    def test_the_last_measurement_of_a_measured_qubit_is_kept(self):
        spec = from_qasm(
            HEADER + "qreg q[2];\ncreg c[2];\nh q[0];\nmeasure q[0] -> c[0];\n"
            "x q[0];\nmeasure q -> c;\n"
        )
        assert [(g.name, g.qubits, g.data) for g in spec.gates] == [
            ("H", (0,), ()),
            ("Measure", (0,), (0,)),
            ("X", (0,), ()),
            ("Measure", (0,), (0,)),
            ("Measure", (1,), (1,)),
        ]

    def test_a_reset_and_a_barrier_are_kept(self):
        spec = from_qasm(
            HEADER + "qreg q[2];\nx q[0];\nreset q[0];\nbarrier q[1], q[0];\nh q;\n"
        )
        assert gates(spec)[:3] == [("X", (0,)), ("Reset", (0,)), ("Barrier", (1, 0))]


class TestControlledPhase:
    SOURCE = HEADER + "qreg q[2];\nh q;\ncu1(pi/3) q[0], q[1];\ncp(0.7) q[1], q[0];\n"

    def test_it_is_built_from_gates_that_every_provider_runs(self):
        names = {gate.name for gate in from_qasm(self.SOURCE).gates}
        assert names == {"H", "PhaseShift", "CNOT"}

    def test_it_can_stay_one_gate(self):
        spec = from_qasm(self.SOURCE, portable=False)
        assert [name for name, _ in gates(spec)] == ["H", "H", "CPHASE", "CPHASE"]

    def test_both_forms_are_the_same_circuit(self):
        np.testing.assert_allclose(
            state(from_qasm(self.SOURCE)),
            state(from_qasm(self.SOURCE, portable=False)),
            atol=1e-12,
        )


class TestTheGateTable:
    def test_every_standard_gate_is_a_method_of_the_builder(self):
        methods = {entry.method for entry in STANDARD.values()} - {None}
        assert all(callable(getattr(CircuitBuilder, method)) for method in methods)

    @pytest.mark.parametrize("name", sorted(set(STANDARD) | set(PRELUDE)))
    def test_every_known_gate_reads(self, name):
        if name in ("U", "CX", "mcx"):
            pytest.skip("not a gate of qelib1.inc")
        if name in STANDARD:
            n_angles, n_qubits = STANDARD[name].n_angles, STANDARD[name].n_qubits
        else:
            definition = parse_gate(PRELUDE[name], Library())
            n_angles, n_qubits = len(definition.params), len(definition.qubits)
        angles = "(" + ", ".join(["0.3"] * n_angles) + ")" if n_angles else ""
        qubits = ", ".join(f"q[{k}]" for k in range(n_qubits))
        spec = from_qasm(HEADER + f"qreg q[{n_qubits}];\n{name}{angles} {qubits};\n")
        assert spec.n_qubits == n_qubits


class TestErrors:
    @pytest.mark.parametrize(
        "source, message",
        [
            ("qreg q[1];", "line 1: an OpenQASM 2.0 program starts with"),
            ("OPENQASM 3.0;\nqubit q;", "line 1: OpenQASM 3.0 is not supported"),
            (
                "OPENQASM 2.0;\nqreg q[1];\nh q[0];",
                "line 3: the gate 'h' is not defined; add `include",
            ),
            (HEADER + "qreg q[1];\nfoo q[0];", "line 4: the gate 'foo' is not defined"),
            (HEADER + 'include "other.inc";', 'line 3: cannot include "other.inc"'),
            (
                HEADER + "qreg q[1];\ncreg c[1];\nif (c == 1) x q[0];",
                "line 5: classical control",
            ),
            (
                HEADER + "opaque magic a;\nqreg q[1];\nmagic q[0];",
                "line 5: the gate 'magic' is opaque",
            ),
            (HEADER + "qreg q[2];\nrx q[0];", "line 4: the gate 'rx' takes 1 angle"),
            (HEADER + "qreg q[2];\ncx q[0];", "line 4: the gate 'cx' takes 0 angle"),
            (
                HEADER + "qreg q[2];\ncx q[0], q[0];",
                "line 4: the gate 'cx' uses a qubit twice",
            ),
            (
                HEADER + "qreg q[2];\nh r[0];",
                "line 4: the quantum register 'r' is not declared",
            ),
            (HEADER + "qreg q[2];\nh q[2];", r"line 4: q\[2\] is out of range"),
            (
                HEADER + "qreg q[2];\nqreg q[1];",
                "line 4: the register 'q' is declared twice",
            ),
            (
                HEADER + "qreg a[2];\nqreg b[3];\ncx a, b;",
                "line 5: the registers of one gate differ",
            ),
            (
                HEADER + "qreg q[1];\nh q[0]",
                "line 4: expected ';', got the end of the file",
            ),
            (HEADER + "qreg q[1];\nh q[0];\n@", "line 5: unexpected character '@'"),
            (HEADER + "gate g a { h b; }", "line 3: 'b' is not a qubit of the gate 'g'"),
            (
                HEADER + "gate g a { h a; }\ngate g a { x a; }",
                "line 4: the gate 'g' is defined twice",
            ),
            (HEADER + "h q[0];", "line 3: the quantum register 'q' is not declared"),
            (HEADER, "the program declares no qubits"),
            (HEADER + "qreg q[1];\nrx(1/0) q[0];", "cannot compute 1 / 0"),
            (HEADER + "qreg q[1];\nrx(exp(10000)) q[0];", "cannot compute exp"),
            (HEADER + "qreg q[1];\nrx(sqrt(0-1)) q[0];", "cannot compute sqrt"),
            (HEADER + "qreg q[1];\nrx(1e400) q[0];", "not a finite number"),
            (HEADER + "qreg q[1];\nrx((0-1)^0.5) q[0];", "cannot add the gate rx"),
            (HEADER + "gate g a { g a; }\nqreg q[1];", "line 3: the gate 'g' is not"),
            (HEADER + "qreg q[1]; /* x q[0];", "line 3: the comment is not closed"),
            (HEADER + "qreg q[0];", "line 3: the register 'q' has no bits"),
            ("", "line 1: an OpenQASM 2.0 program starts with"),
            ("OPENQASM", "line 1: expected the version after `OPENQASM`"),
            (HEADER + "gate g(a) a { rz(a) a; }", "line 3: the gate 'g' repeats an"),
            (HEADER + "qreg q[1];\nrz(10^400) q[0];", "the result is too large"),
            (HEADER + "qreg q[1];\nrz(10^200 * 10^200) q[0];", "not a finite number"),
            (HEADER + "qreg q[1];\nrz(9^9^9^9) q[0];", "the result is too large"),
        ],
    )
    def test_the_message_names_the_line_and_the_construct(self, source, message):
        with pytest.raises(ConversionError, match=message):
            from_qasm(source)

    def test_a_conversion_error_is_a_value_error(self):
        assert issubclass(ConversionError, ValueError)


@pytest.mark.pennylane
def test_openqasm_written_by_pennylane_gives_the_state_of_pennylane():
    import pennylane as qml

    @qml.qnode(qml.device("default.qubit", wires=3))
    def circuit(angle):
        qml.Hadamard(0)
        qml.CNOT([0, 1])
        qml.RY(angle, wires=2)
        qml.CRZ(0.4, wires=[1, 2])
        qml.Toffoli([0, 1, 2])
        qml.IsingZZ(0.3, wires=[0, 2])
        qml.T(1)
        return qml.state()

    # PennyLane puts wire 0 first too, so the two states compare as they are.
    expected = np.asarray(circuit(0.7))
    actual = state(from_qasm(qml.to_openqasm(circuit)(0.7)))
    pivot = np.argmax(np.abs(expected))
    phase = actual[pivot] / expected[pivot]
    np.testing.assert_allclose(actual, phase * expected, atol=1e-9)


class TestSmallTextsThatAskForTooMuch:
    """A few hundred bytes must not be able to take all the memory or the time of
    the process that reads them. Each of these is refused with a ConversionError."""

    def test_definitions_that_double_the_gates_at_every_level(self):
        levels = "".join(
            f"gate g{k} a {{ g{k - 1} a; g{k - 1} a; }}\n" for k in range(1, 41)
        )
        source = HEADER + "gate g0 a { h a; }\n" + levels + "qreg q[1];\ng40 q[0];\n"
        assert len(source) < 2000
        with pytest.raises(ConversionError, match="more than 1,000,000 gates"):
            from_qasm(source)

    def test_definitions_that_double_and_add_no_gate(self):
        # Nothing reaches the builder, so the limit counts the calls themselves.
        levels = "".join(
            f"gate g{k} a {{ g{k - 1} a; g{k - 1} a; }}\n" for k in range(1, 41)
        )
        source = HEADER + "gate g0 a { }\n" + levels + "qreg q[1];\ng40 q[0];\n"
        with pytest.raises(ConversionError, match="more than 1,000,000 gates"):
            from_qasm(source)

    @pytest.mark.parametrize("statement", ["h q;", "reset q;", "measure q -> c;"])
    def test_a_whole_register_named_again_and_again(self, statement, monkeypatch):
        # The real limit takes a second to reach; a small one shows the same stop,
        # in the parser, at the line that goes over it.
        from eigenkit.interop import _qasm

        monkeypatch.setattr(_qasm, "MAX_GATES", 250)
        source = HEADER + "qreg q[100];\ncreg c[100];\n" + (statement + "\n") * 3
        with pytest.raises(ConversionError, match="line 7: the program has more than"):
            from_qasm(source)

    def test_forty_lines_on_a_large_register_stop_at_the_limit(self):
        source = HEADER + "qreg q[100000];\n" + "h q;\n" * 40
        with pytest.raises(ConversionError, match="line 14: the program has more"):
            from_qasm(source)

    @pytest.mark.parametrize(
        "declaration, what",
        [
            ("qreg q[100000000];\nh q;", "qubits"),
            ("qreg a[60000];\nqreg b[60000];", "qubits"),
            ("qreg q[1];\ncreg c[100000000];", "classical bits"),
        ],
    )
    def test_registers_larger_than_any_device(self, declaration, what):
        with pytest.raises(ConversionError, match=f"more than 100,000 {what}"):
            from_qasm(HEADER + declaration)

    def test_a_register_of_the_largest_size_is_read(self):
        spec = from_qasm(HEADER + "qreg q[100000];\nx q[99999];")
        assert spec.n_qubits == 100_000

    @pytest.mark.parametrize(
        "statement",
        ["qreg q[" + "9" * 5000 + "];", "qreg q[1];\nrx(" + "9" * 5000 + ") q[0];"],
    )
    def test_a_number_of_thousands_of_digits(self, statement):
        with pytest.raises(ConversionError, match="too many digits"):
            from_qasm(HEADER + statement)

    @pytest.mark.parametrize(
        "angle",
        ["(" * 20000 + "1" + ")" * 20000, "-" * 20000 + "1", "+".join(["1"] * 20000)],
        ids=["parentheses", "signs", "a sum of twenty thousand terms"],
    )
    def test_an_angle_nested_thousands_of_levels_deep(self, angle):
        with pytest.raises(ConversionError, match="nested too deeply"):
            from_qasm(HEADER + f"qreg q[1];\nrx({angle}) q[0];")

    def test_definitions_nested_thousands_of_levels_deep(self):
        chain = "".join(f"gate g{k} a {{ g{k - 1} a; }}\n" for k in range(1, 3000))
        source = HEADER + "gate g0 a { h a; }\n" + chain + "qreg q[1];\ng2999 q[0];"
        with pytest.raises(ConversionError, match="nested too deeply"):
            from_qasm(source)

    def test_a_long_run_of_comments_that_never_close(self):
        with pytest.raises(ConversionError, match="the comment is not closed"):
            from_qasm(HEADER + "/*" * 200_000)


class TestTheBitsOfTheMeasurementsLeftOut:
    """Leaving out the last measurements is silent only when they write qubit i to
    bit i for every qubit, which is what `Circuit.sample()` returns anyway."""

    def test_every_qubit_to_its_own_bit_is_silent(self, recwarn):
        from_qasm(HEADER + "qreg q[2];\ncreg c[2];\nh q[0];\nmeasure q -> c;")
        assert not recwarn.list

    def test_a_circuit_without_measurements_is_silent(self, recwarn):
        from_qasm(HEADER + "qreg q[2];\nh q[0];")
        assert not recwarn.list

    @pytest.mark.parametrize(
        "measurements, pairs",
        [
            ("measure q[0] -> c[1];\nmeasure q[1] -> c[0];", "0 -> 1, 1 -> 0"),
            ("measure q[1] -> c[0];", "1 -> 0"),
            ("measure q[0] -> c[0];", "0 -> 0"),
        ],
        ids=["bits in another order", "one qubit to another bit", "not every qubit"],
    )
    def test_another_mapping_warns_and_names_it(self, measurements, pairs):
        source = HEADER + "qreg q[2];\ncreg c[2];\nx q[0];\n" + measurements
        with pytest.warns(UserWarning, match=f"qubit -> bit: {pairs}\\)"):
            spec = from_qasm(source)
        assert gates(spec) == [("X", (0,))]

    def test_measurements_that_are_kept_do_not_warn(self, recwarn):
        from_qasm(
            HEADER + "qreg q[2];\ncreg c[2];\nmeasure q[0] -> c[1];\nh q[0];\n"
            "measure q[1] -> c[0];"
        )
        assert not recwarn.list
