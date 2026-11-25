# Programs as data — design

**Status: built** (`gsvk/program.py`, `tests/test_program_data.py`).

A `gsvk.Program` is a program in the program language (gsvk/_trace.py),
traced once and kept as arrays:
- **Saved form:** the arrays save to an npz file and load back to the same
  program.
- **Identity:** its digest is the hash of the arrays.
- **Use:** a Program is called like the function it came from, so it runs
  wherever a program function runs and composes with other programs.

gsvk gives a program no meaning beyond its arithmetic. What its parameters
stand for, and what its outputs are for, belong to the caller.

## 1. Tracing

```python
import gsvk
from gsvk import ops

def residual(E, p, k):
    return [p[1] * (E[0][1] - p[0])]

P = gsvk.Program(residual, ('basis', 'row'))
L = gsvk.Program(lambda r, p, k: 0.5 * ops.wrap(r, k.m) ** 2, ('value', 'row'))
```

The parameters are positional, with the scalars `k` last. Each of the
others has a kind:

| Kind | Read as | Leaf |
|---|---|---|
| `'basis'` | `E[j][c]`: basis slot j applied to component c (a gather's E) | `('arg', i, j, c)` |
| `'row'` | `p[c]`: column c of a per-sample row (a gather's or scatter's input) | `('arg', i, c, -1)` |
| `'value'` | one value (a Map's element, or a value another program passes) | `('arg', i, -1, -1)` |

- **Scalars** are read by name (`k.m`). The Program records the names it
  reads, sorted.
- **Outputs** are a list of values, or one value. A call returns them in
  the same shape.
- **What is stored:** only the nodes the outputs depend on, in creation
  order, so operands come before their users.

## 2. The arrays

| Key | dtype | Content |
|---|---|---|
| `isa` | int64 () | the instruction set's version (§5) |
| `opnames` | unicode | the ops the program uses, by name: the arithmetic ops of gsvk/_trace.py, and the leaves `lit`, `arg`, `k` |
| `op` | int16 (N,) | each node's op, an index into `opnames` |
| `args` | int32 (N, 3) | operands (node indices); a literal's index into `lits`; a scalar's index into `scalars`; a parameter leaf's (parameter, a, b). Unused slots are −1. |
| `lits` | uint32 (L,) | the literals' float32 bits: −0.0 and 0.0 stay apart |
| `outs` | int32 (M,) | the output nodes |
| `single` | bool () | the program returned one value, not a list |
| `params` | unicode (P,) | each parameter's kind |
| `names` | unicode (P + 1,) | the parameters' names, k's last, for the printer and the errors |
| `scalars` | unicode (S,) | the scalars' names |

`Program.from_arrays` checks the arrays and refuses:
- a key it doesn't expect, or a missing one;
- an op this gsvk doesn't know, or a newer instruction set;
- an operand at or after its user, or an op with the wrong number of
  operands;
- a leaf that names no parameter or scalar, or reads a parameter against its
  kind.

Every array is numeric or fixed-width unicode, so an npz file loads with
`allow_pickle=False`. The digest is SHA-256 over the keys in sorted order:
for each, its name, dtype, shape and bytes.

`str(P)` prints the program, one node per line:

    program(E: basis, p: row, k) -> [%4]
      %0 = p[1]
      %1 = E[0][1]
      %2 = p[0]
      %3 = sub %1 %2
      %4 = mul %0 %3

## 3. Calling a Program

**Inside another program's trace**, a Program replays its nodes into that
trace through the trace's own `Graph.op`, so the trace's folding applies as
it would to the function. It runs wherever a program function does:
- as the fn of a Gather, Scatter or Map;
- inside `gsvk.vjp` and `gsvk.jvp`;
- through `gsvk.Derivatives`;
- inside another Program's function, when that one is traced.

A Gather of a loaded Program compiles the same tape as a Gather of the
function, instruction for instruction (tests/test_program_data.py).

**The arguments** are what the program reads:
- `x[j][c]` of a basis argument;
- `x[c]` of a row argument;
- a value argument itself;
- `getattr(k, name)` of the scalars, or `k[name]` when k is a dict.

Traced values and numbers mix: a number becomes a literal. The call joins
the trace of its k, or else of the first argument that has one.

**On numbers**, when no argument is traced, it evaluates in float64. These
are the reference semantics the shaders match (`_EVAL`), with float32
literals as traced. Arguments may be numpy arrays, which broadcast.

## 4. Limits: `check()`

`P.check()` compiles the tapes gsvk's kernels compile for a program and its
derivatives, and tests the limits:
- **Tapes:** the forward tape; then, for the variables (the basis entries
  and values the program reads), the reverse (vjp), forward (jvp) and
  Jacobian tapes.
- **Tape limits:** 512 instructions, 32 literals, 256 registers.
- **Program limits:** 64 basis entries, 16 scalars.

It returns each tape's (instructions, registers, literals) and raises
`InvalidError` past a limit. A kernel adds its own operations around a
program (a client's loss, weights, saved state), so binding can still fail
where `check()` passes. A client that composes programs checks its own
composition the same way.

## 5. Versioning

An op is identified by its name. `ISA` is the instruction set's version:
- an op's name never changes meaning, and an op with new semantics gets a
  new name;
- a gsvk that adds ops raises `ISA`;
- an older gsvk refuses a program with a newer `isa`, or one that names an
  op it doesn't know;
- a newer gsvk reads every older program.

## 6. Spaces as data

A space is data too (docs/SPACES.md §3.5). `Space.arrays()` holds every
field of every dim, and `Space.from_arrays` rebuilds it through
`Space1D`'s checks.
