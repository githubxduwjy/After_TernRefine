# Qwen PT2 status

Qwen3-8B is not a strict large-model reproduction target in this compact
anonymous artifact. The external PT2 initializer can be inspected through the
sidecar adapter, but this package does not claim that a Qwen PT2 checkpoint
passes the strict deployed-state export/reload parity gate.

For any external Qwen checkpoint supplied by a reviewer, report separately:

- targeted layer/module capture completeness;
- finite and legal ternary states, codebook values, and SSR permutation;
- sidecar/checkpoint agreement in the deployed coordinate system;
- exact discrete-state parity before applying any dtype-aware numerical tolerance.

The absence of a strict parity pass is a scope limitation, not evidence that
Qwen3-8B is incompatible with the refinement rule. This artifact keeps the
clean large-model runnable example on Llama-2-7B; its external PT2 state must
still be independently audited before use.
