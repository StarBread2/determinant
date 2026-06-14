import numpy as np
import sympy as sp
import re
from fractions import Fraction
from typing import Any, List, Optional, Union
from dataclasses import dataclass


# =========================
# Result Container
# =========================
@dataclass
class MatrixResult:
    determinant: Any
    simplified: Any
    numeric_value: Optional[float]
    is_singular: bool
    inverse: Optional[sp.Matrix] = None


# =========================
# Matrix Parser (REGEX + SPLIT)
# =========================
class MatrixParser:

    @staticmethod
    def parse_element(element: str) -> Any:
        element = element.strip()

        # Fraction
        if "/" in element and not any(c.isalpha() for c in element):
            try:
                num, den = element.split("/")
                return Fraction(int(num), int(den))
            except Exception:
                pass

        # sqrt(...)
        if element.startswith("sqrt(") and element.endswith(")"):
            inner = element[5:-1]
            return sp.sqrt(sp.sympify(inner))

        # constants
        if element in ("pi", "π"):
            return sp.pi
        if element == "e":
            return sp.E

        # symbolic / expression
        try:
            return sp.sympify(element)
        except Exception:
            return sp.symbols(element)

    @staticmethod
    def parse_matrix(matrix_input: str) -> List[List[Any]]:
        s = matrix_input.strip()

        if not (s.startswith("[") and s.endswith("]")):
            raise ValueError("Matrix must be enclosed in [ ]")

        # remove outer brackets
        s = s[1:-1].strip()

        # normalize row separators: ],[ or ];[
        s = re.sub(r"\]\s*[,;]\s*\[", "]|[", s)

        # split rows
        row_strings = re.split(r"\]\s*\|\s*\[", s)

        rows = []
        for row in row_strings:
            row = row.strip("[] \t\n")
            if not row:
                continue

            # split elements (ignore commas inside parentheses)
            elements = re.split(r",(?![^()]*\))", row)
            rows.append([MatrixParser.parse_element(e) for e in elements])

        if not rows:
            raise ValueError("Empty matrix")

        row_lengths = [len(r) for r in rows]
        if len(set(row_lengths)) != 1:
            raise ValueError(f"Inconsistent row lengths: {row_lengths}")

        if len(rows) != row_lengths[0]:
            raise ValueError(f"Matrix must be square (got {len(rows)}×{row_lengths[0]})")

        return rows


# =========================
# Calculator
# =========================
class AdvancedMatrixCalculator:

    def __init__(self, matrix_input: Union[str, List[List[Any]]]):
        self.parsed = (
            MatrixParser.parse_matrix(matrix_input)
            if isinstance(matrix_input, str)
            else matrix_input
        )
        self.n = len(self.parsed)
        self.M = sp.Matrix(self.parsed)

    def calculate_all(self) -> MatrixResult:
        det = self.M.det()
        simp = sp.simplify(det)

        try:
            num = float(simp.evalf())
        except Exception:
            num = None

        singular = simp == 0
        inv = None

        if not singular and self.n <= 4:
            try:
                inv = self.M.inv()
            except Exception:
                pass

        return MatrixResult(det, simp, num, singular, inv)

    def get_properties(self) -> dict:
        props = {
            "size": f"{self.n}×{self.n}",
            "trace": self.M.trace(),
            "rank": self.M.rank(),
        }
        try:
            props["eigenvalues"] = self.M.eigenvals()
        except Exception:
            props["eigenvalues"] = "Unavailable"
        return props

    def pretty_print(self):
        print("\n" + "=" * 60)
        print(f"Matrix ({self.n}×{self.n})")
        print("=" * 60)
        print(sp.pretty(self.M))
        print("=" * 60)

    def format_result(self, result: MatrixResult) -> str:
        out = []
        out.append("\n" + "=" * 60)
        out.append("CALCULATION RESULTS")
        out.append("=" * 60)
        out.append(f"\nDeterminant:\n  {result.simplified}")

        if result.numeric_value is not None:
            out.append(f"\nNumeric value:\n  {result.numeric_value:.10g}")

        if result.is_singular:
            out.append("\nMatrix is SINGULAR (not invertible)")
        else:
            out.append("\nMatrix is NON-SINGULAR (invertible)")
            if result.inverse is not None:
                out.append("\nInverse:")
                out.append(sp.pretty(result.inverse))

        props = self.get_properties()
        out.append("\nAdditional Properties:")
        out.append(f"  • Trace: {props['trace']}")
        out.append(f"  • Rank: {props['rank']}")

        return "\n".join(out)


# =========================
# Interactive CLI
# =========================
class InteractiveCalculator:

    EXAMPLES = {
        "1": ("Basic 2×2", "[[1, 2], [3, 4]]"),
        "2": ("Symbolic 2×2", "[[a, b], [c, d]]"),
        "3": ("Fractions", "[[1/2, 1/3], [2/3, 3/4]]"),
        "4": ("Square roots", "[[sqrt(2), sqrt(3)], [sqrt(5), sqrt(7)]]"),
        "5": ("Mixed 3×3", "[[x, y, 1], [2, 3, z], [a, b, c]]"),
        "6": ("Complex", "[[1, sqrt(2), 1/3], [sqrt(3), 2, 5/6], [7, 8, 9]]"),
        "7": ("Constants", "[[pi, e], [sqrt(2), 1/3]]"),
        "8": ("Identity 3×3", "[[1, 0, 0], [0, 1, 0], [0, 0, 1]]"),
    }

    @staticmethod
    def menu():
        print("\n" + "=" * 60)
        print("ADVANCED MATRIX CALCULATOR")
        print("=" * 60)
        print("1. Use example")
        print("2. Enter custom matrix")
        print("3. Exit")
        return input("Choice: ").strip()

    @classmethod
    def select_example(cls) -> str:
        print("\n" + "=" * 60)
        print("EXAMPLE MATRICES")
        print("=" * 60)
        for k, (name, mat) in cls.EXAMPLES.items():
            print(f"{k}. {name:15} → {mat}")
        choice = input("Select (1-8): ").strip()
        return cls.EXAMPLES.get(choice, cls.EXAMPLES["1"])[1]

    @classmethod
    def run(cls):
        while True:
            c = cls.menu()
            if c == "3":
                print("Goodbye!")
                break

            if c == "1":
                mat = cls.select_example()
                print(f"\nSelected: {mat}")
            else:
                mat = input("Matrix: ")

            try:
                calc = AdvancedMatrixCalculator(mat)
                calc.pretty_print()
                result = calc.calculate_all()
                print(calc.format_result(result))
            except Exception as e:
                print(f"\n❌ Error: {e}")

            input("\nPress Enter to continue...")


# =========================
# Batch Demo
# =========================
def batch_demo():
    tests = [
        ("Identity", "[[1,0],[0,1]]"),
        ("Singular", "[[1,2],[2,4]]"),
        ("Symbolic", "[[a,b],[c,d]]"),
        ("Fractions", "[[1/2,1/3],[1/4,1/5]]"),
    ]

    for name, m in tests:
        print("\n" + "-" * 60)
        print(name, m)
        calc = AdvancedMatrixCalculator(m)
        r = calc.calculate_all()
        print("Det =", r.simplified)


# =========================
# Entry Point
# =========================
if __name__ == "__main__":
    InteractiveCalculator.run()
    # batch_demo()
