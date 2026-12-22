# Verifier isolation prototype note (round 13)

Tried compiling candidate and harness as separate translation units to close all
candidate-macro interference. Prototype failed: the harness calls candidate
functions with no prototypes (valid 0/10; `call to undeclared function`).
To adopt later, first synthesize declarations from candidate definitions (or
prompt signatures) and add them to the harness TU. Current combined-TU verifier
with 7/7 tests remains in place; no regression.

## Adopted (round 14)

With `-Wno-implicit-function-declaration` on the harness TU and `-Dmain=__soma_candidate_main`
on the candidate TU, valid refs pass 10/10 and all prior macro attacks are rejected.
The isolated design is now adopted in both verifiers; 7/7 tests OK. New central sha
d89ac6e63c33b85d065ea7b38839fcc0a138607e65e3d7d34d8afb285d99bba5.
