from sympy import Matrix, simplify, pretty
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application
)
from typing import List, Tuple

# Enable implicit multiplication
TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
)

# format sympy determinant result 
def format_math(expr):
    s = pretty(expr)      # makes √ and powers
    s = s.replace('*', '')  # remove multiplication symbols
    return s

# If input got passed to cli check then throw an error
def validate_square_matrix(matrix: Matrix, size: int) -> None:
    if matrix.rows != size or matrix.cols != size:
        raise ValueError(f"Expected a {size}x{size} matrix.")

# 2X2 determinant steps
def determinant_2x2_steps(matrix: Matrix) -> Tuple[List[str], object]:
    validate_square_matrix(matrix, 2)

    a, b = matrix[0, 0], matrix[0, 1]
    c, d = matrix[1, 0], matrix[1, 1]

    steps = [
        "Step 1: Identify matrix entries:",
        f"a = {a}, b = {b}, c = {c}, d = {d}",
        "\nStep 2: Compute ad and bc:",
        f"ad = {a} * {d} = {a * d}",
        f"bc = {b} * {c} = {b * c}",
        "\nStep 3: Subtract bc from ad:"
    ]

    determinant = simplify(a * d - b * c)
    steps.append(f"det = ad - bc = {determinant}")

    return steps, determinant

# 3x3 determinant steps
def determinant_3x3_steps(matrix: Matrix) -> Tuple[List[str], object]:
    validate_square_matrix(matrix, 3)

    a, b, c = matrix[0, :]
    d, e, f = matrix[1, :]
    g, h, i = matrix[2, :]

    steps = [
        "Step 1: Expand along the first row:",
        f"a={a}, b={b}, c={c}",
        f"d={d}, e={e}, f={f}",
        f"g={g}, h={h}, i={i}",
        "\nStep 2: Compute 2x2 minors:"
    ]

    m11 = e * i - f * h
    m12 = d * i - f * g
    m13 = d * h - e * g

    steps.extend([
        f"M11 = ei - fh = {m11}",
        f"M12 = di - fg = {m12}",
        f"M13 = dh - eg = {m13}",
        "\nStep 3: Apply cofactor signs:"
    ])

    term1 = a * m11
    term2 = -b * m12
    term3 = c * m13

    steps.extend([
        f"+ a(M11) = {a}({m11}) = {term1}",
        f"- b(M12) = {b}({m12}) = {term2}",
        f"+ c(M13) = {c}({m13}) = {term3}",
        "\nStep 4: Add all terms:"
    ])

    determinant = simplify(term1 + term2 + term3)
    steps.append(f"det = {determinant}")

    return steps, determinant


# Terminal
# Get input in terminal (if size != to choosen then retun error)
def get_matrix_from_user(size: int) -> Matrix:
    rows = []
    print(f"\nEnter the matrix entries row by row ({size} values per row).")
    print("You may use variables, fractions (1/2), sqrt(2), etc.\n")

    def normalize(expr: str) -> str:
        return expr.replace("√", "sqrt")

    for i in range(size):
        while True:
            try:
                row_input = input(f"Row {i + 1}: ").strip().split()
                if len(row_input) != size:
                    raise ValueError("Incorrect number of elements.")

                row = [
                    parse_expr(
                        normalize(expr),
                        transformations=TRANSFORMATIONS
                    )
                    for expr in row_input
                ]
                rows.append(row)
                break
            except Exception as e:
                print("Invalid input. Please try again.")

    return Matrix(rows)


def main():
    print("Symbolic Determinant Calculator (SymPy)")
    print("=====================================")

    while True:
        # ---- Choose matrix size ----
        while True:
            choice = input("\nChoose matrix size (2 or 3): ").strip()
            if choice in {"2", "3"}:
                size = int(choice)
                break
            print("Please enter 2 or 3.")

        # ---- Input matrix ----
        matrix = get_matrix_from_user(size)

        # ---- Display matrix ----
        print("\nMatrix entered:")
        for row in matrix.tolist():
            print(row)

        # ---- Compute determinant ----
        if size == 2:
            steps, det = determinant_2x2_steps(matrix)
        else:
            steps, det = determinant_3x3_steps(matrix)

        # ---- Show steps ----
        print("\n--- Determinant Steps ---")
        for step in steps:
            print(step)

        print("\nFinal Determinant:")
        print(format_math(det))

        # ---- Ask to repeat ----
        again = input("\nCompute another matrix? (y/n): ").strip().lower()
        if again != "y":
            print("\nGoodbye")
            break

if __name__ == "__main__":
    main()
