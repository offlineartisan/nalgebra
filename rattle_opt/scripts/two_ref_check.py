#!/usr/bin/env python3
"""Two-reference compatibility (vs upstream) and accuracy (vs exact rational Q) audit."""
import json
import struct
import sys
from fractions import Fraction


def bits_to_f64(b: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", b))[0]


def f64_to_bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def ulp_diff(a: float, b: float) -> int:
    ua = f64_to_bits(a)
    ub = f64_to_bits(b)
    sa = -(ua & ((1 << 63) - 1)) if (ua >> 63) else ua
    sb = -(ub & ((1 << 63) - 1)) if (ub >> 63) else ub
    return abs(sa - sb)


def exact_spmm_q(nrows, ncols, nrhs, beta_q, alpha_q, row_offsets, col_indices, vals_q, b_q, c0_q):
    """Exact rational C <- beta * C0 + alpha * A * B (column-major)."""
    out_q = [Fraction(0)] * (nrows * nrhs)
    for j in range(nrhs):
        b_off = j * ncols
        c_off = j * nrows
        for i in range(nrows):
            dot = Fraction(0)
            for p in range(row_offsets[i], row_offsets[i + 1]):
                dot += vals_q[p] * b_q[b_off + col_indices[p]]
            out_q[c_off + i] = beta_q * c0_q[c_off + i] + alpha_q * dot
    return out_q


def compare_arm(name, cand_bits, up_bits, exact_q):
    assert len(cand_bits) == len(up_bits) == len(exact_q)
    n = len(cand_bits)
    compat_diffs = 0
    max_compat_ulp = 0
    max_compat_abs = 0.0
    worst_compat = None

    max_cand_err_q = Fraction(0)
    max_up_err_q = Fraction(0)
    closer = 0
    farther = 0
    tied = 0
    worst_acc = None

    for idx in range(n):
        c_val = bits_to_f64(cand_bits[idx])
        u_val = bits_to_f64(up_bits[idx])
        q_val = exact_q[idx]
        c_q = Fraction(c_val)
        u_q = Fraction(u_val)
        err_c = abs(c_q - q_val)
        err_u = abs(u_q - q_val)
        if err_c > max_cand_err_q:
            max_cand_err_q = err_c
            worst_acc = (idx, float(q_val), u_val, c_val, float(err_u), float(err_c))
        if err_u > max_up_err_q:
            max_up_err_q = err_u

        if cand_bits[idx] != up_bits[idx]:
            compat_diffs += 1
            du = ulp_diff(c_val, u_val)
            da = abs(c_val - u_val)
            if da > max_compat_abs or (da == max_compat_abs and du > max_compat_ulp):
                max_compat_abs = da
                max_compat_ulp = du
                worst_compat = (idx, float(q_val), u_val, c_val, du, da)
            if err_c < err_u:
                closer += 1
            elif err_c > err_u:
                farther += 1
            else:
                tied += 1

    print(
        f"{name:22s} | n={n:3d} | vs upstream: diffs={compat_diffs:3d} max_ulp={max_compat_ulp:3d} max_abs={max_compat_abs:.3e} | "
        f"vs exact Q: up_max={float(max_up_err_q):.3e} cand_max={float(max_cand_err_q):.3e} "
        f"(closer={closer}, farther={farther}, tied={tied})"
    )
    if worst_compat is not None:
        idx, qv, uv, cv, du, da = worst_compat
        print(f"   worst compat idx={idx}: Q={qv:.17g}  upstream={uv:.17g}  cand={cv:.17g}  (ulp={du}, abs={da:.3e})")
    if worst_acc is not None:
        idx, qv, uv, cv, eu, ec = worst_acc
        print(f"   worst vs Q   idx={idx}: Q={qv:.17g}  upstream={uv:.17g} (err={eu:.3e})  cand={cv:.17g} (err={ec:.3e})")


def main():
    up_path = sys.argv[1]
    cand_path = sys.argv[2]
    up = json.loads(open(up_path).read())
    cand = json.loads(open(cand_path).read())

    # Verify identical inputs
    for k in ("nrows", "ncols", "nrhs", "beta_bits", "alpha_bits", "row_offsets", "col_indices", "values_bits", "b_bits", "c0_bits"):
        assert up[k] == cand[k], f"input mismatch on {k}"

    nrows, ncols, nrhs = up["nrows"], up["ncols"], up["nrhs"]
    beta_q = Fraction(bits_to_f64(up["beta_bits"]))
    alpha_q = Fraction(bits_to_f64(up["alpha_bits"]))
    vals_q = [Fraction(bits_to_f64(x)) for x in up["values_bits"]]
    b_q = [Fraction(bits_to_f64(x)) for x in up["b_bits"]]
    c0_q = [Fraction(bits_to_f64(x)) for x in up["c0_bits"]]

    exact_spmv = exact_spmm_q(nrows, ncols, 1, beta_q, alpha_q, up["row_offsets"], up["col_indices"], vals_q, b_q[:ncols], c0_q[:nrows])
    exact_spmm = exact_spmm_q(nrows, ncols, nrhs, beta_q, alpha_q, up["row_offsets"], up["col_indices"], vals_q, b_q, c0_q)

    print("=== Two-Reference Audit: Compatibility (vs upstream/main) & Accuracy (vs exact Q) ===")
    compare_arm("native SpMV (nrhs=1)", cand["y_na_bits"], up["y_na_bits"], exact_spmv)
    compare_arm("rattle-base SpMV", cand["y_rbase_bits"], up["y_na_bits"], exact_spmv)
    compare_arm("rattle-opt SpMV", cand["y_ropt_bits"], up["y_na_bits"], exact_spmv)
    compare_arm("native SpMM NN (5col)", cand["c_na_nn_bits"], up["c_na_nn_bits"], exact_spmm)
    compare_arm("rattle-base SpMM NN", cand["c_rbase_nn_bits"], up["c_na_nn_bits"], exact_spmm)
    compare_arm("rattle-opt SpMM NN", cand["c_ropt_nn_bits"], up["c_na_nn_bits"], exact_spmm)
    compare_arm("native SpMM NT (5col)", cand["c_na_nt_bits"], up["c_na_nt_bits"], exact_spmm)
    compare_arm("native CSC NN (5col)", cand["c_na_csc_bits"], up["c_na_csc_bits"], exact_spmm)


if __name__ == "__main__":
    main()
