"""Convert an OpenQASM 2.0 file to Python source for eigenkit, from the command line.

```bash
eigenkit-convert circuit.qasm              # print the source
eigenkit-convert circuit.qasm -o circuit.py
```

`python -m eigenkit.convert` is the same command.

The source builds the circuit with `CircuitBuilder`; see
[`eigenkit.interop.to_code`][eigenkit.interop.to_code], which this command calls.
A Qiskit circuit is converted from Python with the same function, or exported
first with `qiskit.qasm2.dump(circuit, "circuit.qasm")`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command and return its exit status.

    Args:
        argv: The arguments, without the program name. Default: `None`, which
            reads them from the command line.

    Returns:
        `0` when the file is converted, `1` when it cannot be.
    """
    from .interop import ConversionError, to_code

    parser = argparse.ArgumentParser(
        prog="eigenkit-convert",
        description="Convert an OpenQASM 2.0 file to Python source for eigenkit.",
    )
    parser.add_argument("source", help="an OpenQASM 2.0 file, or - for standard input")
    parser.add_argument(
        "-o",
        "--output",
        help="the Python file to write (default: print the source)",
    )
    parser.add_argument(
        "--native-cphase",
        action="store_true",
        help="keep a controlled phase gate as one cphase gate, which Braket, IBM "
        "and IQM devices do not take, instead of building it from phase shifts "
        "and CNOT gates",
    )
    arguments = parser.parse_args(argv)

    try:
        if arguments.source == "-":
            text = sys.stdin.read()
        else:
            text = Path(arguments.source).read_text(encoding="utf-8")
        # Windows editors and PowerShell put a byte order mark first.
        text = text.removeprefix("\ufeff")
        code = to_code(text, portable=not arguments.native_cphase)
    except UnicodeDecodeError:
        print(f"{arguments.source}: not a text file in UTF-8", file=sys.stderr)
        return 1
    except (OSError, ConversionError) as error:
        print(f"{arguments.source}: {error}", file=sys.stderr)
        return 1
    if arguments.output is None:
        sys.stdout.write(code)
        return 0
    try:
        Path(arguments.output).write_text(code, encoding="utf-8")
    except OSError as error:
        print(f"{arguments.output}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
