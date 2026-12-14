"""The Python source that `to_code` writes.

The source must build the circuit that the reader builds, so every test here runs
it. It must also keep the names of the original: registers, gate definitions and
parameters.
"""

from __future__ import annotations

import pytest

from eigenkit import convert
from eigenkit.core.builder import CircuitBuilder
from eigenkit.core.ir import CircuitSpec
from eigenkit.interop import ConversionError, from_qasm, to_code
from eigenkit.interop._codegen import _Names


HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'

ADDER = (
    HEADER
    + "gate majority a,b,c { cx c,b; cx c,a; ccx a,b,c; }\n"
    + "gate unmaj a,b,c { ccx a,b,c; cx c,a; cx a,b; }\n"
    + "qreg cin[1];\nqreg a[2];\nqreg b[2];\nqreg cout[1];\ncreg ans[3];\n"
    + "x a[0];\nx b;\n"
    + "majority cin[0],b[0],a[0];\nmajority a[0],b[1],a[1];\n"
    + "cx a[1],cout[0];\n"
    + "unmaj a[0],b[1],a[1];\nunmaj cin[0],b[0],a[0];\n"
    + "measure b[0] -> ans[0];\nmeasure b[1] -> ans[1];\nmeasure cout[0] -> ans[2];\n"
)

SOURCES = {
    "bell": HEADER + "qreg q[2];\ncreg c[2];\nh q[0];\ncx q[0],q[1];\nmeasure q -> c;\n",
    "adder": ADDER,
    "angles": HEADER
    + "gate mix(theta, lambda) a, b { rx(theta/2) a; crz(-lambda^2) a, b; "
    + "u3(theta, lambda - pi, sin(theta) * 2) b; }\n"
    + "qreg data[2];\nqreg anc[1];\n"
    + "mix(0.3, 1e-1) data[0], anc[0];\nmix(-pi/8, 3*pi/4) anc[0], data[1];\n"
    + "u2(0, pi) data[0];\nrzz(1 - (2 - 3)) data[0], data[1];\nry(2^-1) anc[0];\n",
    "every gate": HEADER
    + "qreg q[5];\n"
    + "id q[0]; x q[0]; y q[1]; z q[2]; h q[3]; s q[4]; sdg q[0]; t q[1]; tdg q[2];\n"
    + "sx q[3]; sxdg q[4]; rx(0.1) q[0]; ry(0.2) q[1]; rz(0.3) q[2]; p(0.4) q[3];\n"
    + "u1(0.5) q[4]; u2(0.6,0.7) q[0]; u3(0.8,0.9,1.0) q[1]; u(1.1,1.2,1.3) q[2];\n"
    + "cx q[0],q[1]; cy q[1],q[2]; cz q[2],q[3]; ch q[3],q[4]; swap q[0],q[4];\n"
    + "crx(0.1) q[0],q[2]; cry(0.2) q[1],q[3]; crz(0.3) q[2],q[4];\n"
    + "cu1(0.4) q[0],q[3]; cp(0.5) q[1],q[4]; cu3(0.6,0.7,0.8) q[0],q[1];\n"
    + "cu(0.9,1.0,1.1,1.2) q[1],q[2]; csx q[2],q[3]; rxx(0.1) q[3],q[4];\n"
    + "rzz(0.2) q[0],q[2]; ccx q[0],q[1],q[2]; cswap q[2],q[3],q[4];\n"
    + "rccx q[0],q[2],q[4]; rc3x q[0],q[1],q[2],q[3]; c3x q[1],q[2],q[3],q[4];\n"
    + "c3sqrtx q[0],q[1],q[2],q[3]; c4x q[0],q[1],q[2],q[3],q[4];\n",
    "middle": HEADER
    + "qreg q[2];\ncreg c[2];\nh q[0];\nmeasure q[0] -> c[0];\nreset q[0];\n"
    + "barrier q;\ncx q[0],q[1];\nbarrier q[1];\nmeasure q[1] -> c[1];\n",
}


def run(code: str, name: str = "qc", main: bool = False) -> CircuitSpec:
    """Run the source as a module and return the circuit that it builds."""
    scope = {"__name__": "__main__" if main else "converted"}
    exec(compile(code, "<converted>", "exec"), scope)
    builder = scope[name]
    assert isinstance(builder, CircuitBuilder)
    return builder.build()


class TestTheSourceBuildsTheCircuit:
    @pytest.mark.parametrize("name", sorted(SOURCES))
    @pytest.mark.parametrize("portable", [True, False])
    def test_from_openqasm(self, name, portable):
        code = to_code(SOURCES[name], portable=portable)
        assert run(code) == from_qasm(SOURCES[name], portable=portable)


class TestNames:
    def test_a_register_is_a_list_under_its_name(self):
        code = to_code(ADDER)
        assert "cin = [0]\na = [1, 2]\nb = [3, 4]\ncout = [5]\n" in code
        assert "qc.x(a[0])\nqc.x(b[0])\nqc.x(b[1])\n" in code

    def test_a_definition_is_a_function_under_its_name(self):
        code = to_code(ADDER)
        assert "def majority(qc, a, b, c):\n    qc.cnot(c, b)\n" in code
        assert "majority(qc, cin[0], b[0], a[0])" in code
        assert "unmaj(qc, a[0], b[1], a[1])" in code

    def test_the_default_register_is_plain_indices(self):
        code = to_code(SOURCES["bell"])
        assert "qc.h(0)\nqc.cnot(0, 1)\n" in code
        assert "q = " not in code

    def test_a_long_register_is_a_range(self):
        code = to_code(HEADER + "qreg data[12];\nqreg anc[1];\nh data[11];\n")
        assert "data = list(range(0, 12))\nanc = [12]\n" in code
        assert "qc.h(data[11])" in code

    def test_an_angle_is_written_as_the_source_wrote_it(self):
        code = to_code(SOURCES["angles"])
        assert "import math\n" in code
        assert "def mix(qc, theta, lambda_, a, b):" in code
        assert "    qc.rx(theta / 2, a)\n" in code
        assert "    qc.crz(-lambda_ ** 2, a, b)\n" in code
        assert "    qc.u(theta, lambda_ - math.pi, math.sin(theta) * 2, b)\n" in code
        assert "mix(qc, -math.pi / 8, 3 * math.pi / 4, anc[0], data[1])" in code
        assert "qc.u(math.pi / 2, 0, math.pi, data[0])" in code
        assert "qc.rzz(1 - (2 - 3), data[0], data[1])" in code
        assert "qc.ry(2 ** -1, anc[0])" in code

    def test_a_name_that_python_owns_gets_an_underscore(self):
        code = to_code(
            HEADER
            + "gate print(lambda) qc, in { rz(lambda) qc; cx qc, in; }\n"
            + "qreg np[1];\nqreg list[1];\nprint(0.5) np[0], list[0];\n"
        )
        assert "def print_(qc, lambda_, qc_, in_):" in code
        assert "np_ = [0]\nlist_ = [1]\n" in code
        assert "print_(qc, 0.5, np_[0], list_[0])" in code
        assert run(code).n_qubits == 2

    def test_an_argument_can_carry_the_name_of_a_register(self):
        # Inside `majority`, `a` is the argument, not the register `a`.
        assert run(to_code(ADDER)) == from_qasm(ADDER)


class TestTheFile:
    def test_the_notes_say_what_was_left_out(self):
        code = to_code(SOURCES["bell"])
        assert "# The measurements at the end are left out" in code
        assert all(len(line) <= 88 for line in code.splitlines())

    def test_run_as_a_script_it_prints_the_likely_outcomes(self, capsys):
        run(to_code(SOURCES["bell"]), main=True)
        assert capsys.readouterr().out.splitlines()[:2] == ["11  0.5000", "00  0.5000"]

    def test_a_measurement_in_the_middle_gets_no_simulator_run(self):
        code = to_code(SOURCES["middle"])
        assert "qc.measure(0, 0)\nqc.reset(0)\nqc.barrier()\n" in code
        assert "qc.barrier(1)\nqc.measure(1, 1)\n" in code
        assert "left out" not in code
        assert "__main__" not in code
        run(code, main=True)

    def test_too_many_qubits_get_no_simulator_run(self):
        code = to_code(HEADER + "qreg q[26];\nh q[0];\ncx q[0],q[25];\n")
        assert "__main__" not in code
        assert "Circuit.sample()" in code
        run(code, main=True)

    def test_a_name_keeps_only_what_python_takes_in_a_name(self):
        # U+0BF0 is a number to `str.isalnum`, and no part of a Python name.
        assert _Names().take("a\u0bf0", "weight") == "a"
        assert _Names().take("\u0bf0", "weight") == "weight"

    @pytest.mark.parametrize(
        "angle, message",
        [
            ("1/0", "cannot compute 1 / 0"),
            ("1e999", "not a finite number"),
            ("(0-1)^0.5", "cannot add the gate rz"),
            ("exp(10000)", "cannot compute exp"),
        ],
    )
    def test_an_angle_that_cannot_be_computed_gives_no_source(self, angle, message):
        with pytest.raises(ConversionError, match=message):
            to_code(HEADER + f"qreg q[1];\nrz({angle}) q[0];\n")

    def test_a_standard_gate_gives_way_to_a_gate_of_the_source_of_its_name(self):
        source = (
            HEADER + "gate cp(x) a, b { cx a, b; rx(x) b; }\nqreg q[2];\n"
            "cp(0.5) q[0], q[1];\ncu1(0.3) q[0], q[1];\n"
        )
        code = to_code(source)
        assert "def cp(qc, x, a, b):\n    qc.cnot(a, b)\n    qc.rx(x, b)\n" in code
        assert "def cp_(qc, lambda_, a, b):\n    qc.phase_shift(lambda_ / 2, a)" in code
        assert "\ncp(qc, 0.5, 0, 1)\ncp_(qc, 0.3, 0, 1)\n" in code
        assert run(code) == from_qasm(source)

    def test_a_circuit_spec_is_not_converted(self):
        with pytest.raises(TypeError, match="is a CircuitSpec already"):
            to_code(from_qasm(SOURCES["bell"]))

    def test_a_conversion_error_reaches_the_caller(self):
        with pytest.raises(ConversionError, match="line 4"):
            to_code(HEADER + "qreg q[1];\nfoo q[0];\n")


class TestTheCommand:
    def test_the_short_command_is_declared(self):
        import tomllib
        from importlib import import_module
        from pathlib import Path

        project = tomllib.loads(
            (Path(__file__).parents[2] / "pyproject.toml").read_text()
        )["project"]
        module, _, function = project["scripts"]["eigenkit-convert"].partition(":")
        assert getattr(import_module(module), function) is convert.main

    def test_it_prints_the_source(self, tmp_path, capsys):
        path = tmp_path / "bell.qasm"
        path.write_text(SOURCES["bell"])
        assert convert.main([str(path)]) == 0
        assert capsys.readouterr().out == to_code(SOURCES["bell"])

    def test_it_reads_a_file_with_a_byte_order_mark(self, tmp_path, capsys):
        path = tmp_path / "bell.qasm"
        path.write_text(SOURCES["bell"], encoding="utf-8-sig")
        assert convert.main([str(path)]) == 0
        assert capsys.readouterr().out == to_code(SOURCES["bell"])

    def test_it_writes_the_file(self, tmp_path, capsys):
        path = tmp_path / "adder.qasm"
        path.write_text(ADDER)
        output = tmp_path / "adder.py"
        assert convert.main([str(path), "-o", str(output)]) == 0
        assert capsys.readouterr().out == ""
        assert run(output.read_text()) == from_qasm(ADDER)

    def test_it_can_keep_the_controlled_phase_gate(self, tmp_path, capsys):
        path = tmp_path / "phase.qasm"
        path.write_text(HEADER + "qreg q[2];\ncp(0.3) q[0],q[1];\n")
        assert convert.main([str(path), "--native-cphase"]) == 0
        assert "qc.cphase(0.3, 0, 1)" in capsys.readouterr().out

    def test_an_error_names_the_file_and_the_line(self, tmp_path, capsys):
        path = tmp_path / "broken.qasm"
        path.write_text(HEADER + "qreg q[1];\nfoo q[0];\n")
        assert convert.main([str(path)]) == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "broken.qasm: line 4: the gate 'foo' is not defined" in captured.err

    def test_an_output_that_cannot_be_written_is_an_error(self, tmp_path, capsys):
        path = tmp_path / "bell.qasm"
        path.write_text(SOURCES["bell"])
        output = tmp_path / "no such folder" / "bell.py"
        assert convert.main([str(path), "-o", str(output)]) == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "no such folder" in captured.err

    def test_a_file_that_is_not_text_is_an_error(self, tmp_path, capsys):
        path = tmp_path / "binary.qasm"
        path.write_bytes(b"\xff\xfe\x00 not text")
        assert convert.main([str(path)]) == 1
        assert "binary.qasm: not a text file in UTF-8" in capsys.readouterr().err

    def test_it_reads_standard_input(self, monkeypatch, capsys):
        import io

        monkeypatch.setattr("sys.stdin", io.StringIO(SOURCES["bell"]))
        assert convert.main(["-"]) == 0
        assert capsys.readouterr().out == to_code(SOURCES["bell"])

    def test_an_angle_that_cannot_be_computed_is_an_error(self, tmp_path, capsys):
        path = tmp_path / "zero.qasm"
        path.write_text(HEADER + "qreg q[1];\nrz(1/0) q[0];\n")
        assert convert.main([str(path)]) == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "zero.qasm: cannot compute 1 / 0" in captured.err

    def test_a_missing_file_is_an_error(self, tmp_path, capsys):
        assert convert.main([str(tmp_path / "none.qasm")]) == 1
        assert "none.qasm" in capsys.readouterr().err
