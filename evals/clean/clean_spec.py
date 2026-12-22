# SPDX-License-Identifier: Apache-2.0
"""Helper for writing Soma Clean Bench task specs. See build_clean.py."""


def task(id, title, fn, sig, spec, reference, args, call, examples, prompt_examples, edges, gen,
         mutants, seed, prefix="", doc="", domains=(), sweep=3000):
    """One task.

    sig       the Rust signature line, e.g. `pub fn f(xs: &[i32]) -> i32`
    reference full reference function (same signature), used as solution and as oracle
    args      Rust tuple type for one input, e.g. `(Vec<i32>, u32)`
    call      Rust expression calling `{f}` with the tuple `a`, e.g. `{f}(&a.0, a.1)`
    examples  [(args_expr, expected_expr)] worked by hand from the spec; they check the reference
    edges     [args_expr] hand-picked boundary inputs
    gen       Rust expression using `r` (seeded RNG) producing one Args value
    mutants   [(old, new)] edits to the reference that must be rejected
    """
    assert sig in reference, f"{id}: signature not found verbatim in reference"
    return dict(id=id, title=title, fn=fn, sig=sig, spec=spec, reference=reference, args=args,
                call=call, examples=list(examples), prompt_examples=list(prompt_examples),
                edges=list(edges), gen=gen, mutants=list(mutants), seed=seed, prefix=prefix,
                doc_rs=doc or "/// See the task description.", domains=list(domains), sweep=sweep)
