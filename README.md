# rv64emu

A deterministic RISC-V RV64 emulator core in Rust, built milestone by milestone.

## Goal

The goal is to reproduce the behavior of a RISC-V processor in software,
starting with instruction decoding and execution, then progressively
implementing memory management, privileged execution, interrupts, system
calls and device emulation.

This is not intended to be a simple instruction interpreter. The long-term
ambition is to create a complete enough virtual RISC-V machine to load real
ELF64 executables, execute programs reliably and ultimately boot a small
RISC-V operating system.

The emulator is being developed in Rust, with an emphasis on architectural
correctness, deterministic execution, modular design and extensive automated
testing.

## Project ambitions

The project will progressively work toward:

- **RV64I instruction execution:** Implement the base 64-bit integer
  instruction set, including arithmetic, logical operations, branches, jumps
  and memory access.
- **Extended instruction sets:** Add the multiplication, division and atomic
  instruction extensions (M and A).
- **Executable loading:** Load and execute real RISC-V ELF64 binaries.
- **Privileged architecture:** Implement machine and supervisor privilege
  modes, control and status registers, exceptions and interrupts.
- **Virtual memory:** Implement address translation and Sv39 paging.
- **System interaction:** Support system calls and basic emulated devices.
- **Operating-system execution:** Work toward booting a small RISC-V
  operating system inside the emulator.
- **Correctness and performance:** Validate behavior against precompiled
  architectural test binaries and build reproducible performance benchmarks.

## Status

| Milestone | Scope | Status |
|-----------|-------|--------|
| M1 | RV64I instruction decoder | done |
| M2 | RV64I execution core (CPU state, memory, semantics) | done |
| M3+ | M/A extensions, ELF, privilege modes, CSRs, traps, Sv39, devices, OS boot | not started |

No dependencies, no `unsafe`, builds offline.

```bash
cargo test --workspace --offline
```

## Layout

```
src/
  lib.rs                crate docs and re-exports
  error.rs              ExecutionError (one variant per future exception cause)
  cpu/
    mod.rs              Cpu: fetch -> decode -> execute -> commit PC; step/run
    registers.rs        Register (validated x0-x31), RegisterFile (x0 hardwired)
    state.rs            ExecutionState, StopReason, StepOutcome, RunExit
  decoder/
    mod.rs              decode(), INSTRUCTION_BYTES
    formats.rs          R/I/S/B/U/J field and immediate extraction
    opcode.rs           Opcode (RV64I major opcodes), InstructionLength
    instruction.rs      Instruction (semantic), DecodedInstruction (raw + fields)
    decode.rs           per-opcode validation and construction
    error.rs            DecodeError: Illegal(reason) vs Unsupported(extension)
  memory/
    mod.rs              AccessWidth
    ram.rs              Memory: bounds-checked little-endian RAM at a base address
    error.rs            MemoryError
  execution/
    execute.rs          dispatch Instruction -> family handler, returns Control
    arithmetic.rs       ALU and word-ALU semantics, sign extension
    branches.rs         branches, JAL, JALR, target alignment
    loads_stores.rs     loads and stores
tests/
  common/mod.rs         independent encoder + program harness
  decoder.rs            hand-encoded fixtures for every format, family and error
  decoder_sweep.rs      exhaustive / random sweeps against a MASK/MATCH oracle
  execution.rs          per-instruction architectural behaviour
  programs.rs           whole programs (loops, recursion, memcpy, sort)
```

`memory/ram.rs` is used instead of `memory/memory.rs` because Clippy's
`module_inception` lint rejects a module named after its parent.

## Design decisions

**Two views of an instruction.** `Instruction` is the semantic form the
executor consumes: typed operations (`AluOp`, `LoadOp`, …), validated
`Register`s and sign-extended immediates. It cannot represent encodings that
do not exist (`SUBI`, unsigned `LD`, a 64-bit shift amount in a word shift).
`DecodedInstruction` adds the raw word, opcode, format and format-level
`Fields` for tools and tests.

**Illegal vs unsupported.** A word that fails to decode is either
`Illegal` (reserved or malformed) or `Unsupported(Extension)` (a valid
encoding of M, A, F/D, V, C, Zicsr, Zifencei or the privileged architecture).
Nothing is ever decoded as a fallback or executed as a no-op. Later
milestones add support by moving encodings from `Unsupported` into
`Instruction`.

**Spec-mandated leniency in FENCE.** The specification requires base
implementations to ignore FENCE's `rd`/`rs1` fields and to treat reserved
`fm` values as a normal fence, so those words decode to `Fence`. FENCE
itself has no effect to emulate: a single in-order hart with no caches
already satisfies every ordering.

**Precise errors.** Handlers do every check that can fail before their one
architectural write, and the CPU commits the PC only after success. A failed
step leaves registers, memory and `pc` exactly as they were. This is what
M3's trap handling needs.

**Explicit execution state.** `ECALL`, `EBREAK` and faults move the CPU to
`ExecutionState::Stopped(reason)` with `pc` still on the instruction, the way
an exception records `epc`; they do not retire. A stopped CPU refuses to
step (`ExecutionError::NotRunning`) until the host calls `resume()`, so an
unhandled environment call can never be silently stepped over. Until traps
exist, these stops are how the host handles environment calls.

**Misaligned data accesses are performed.** The specification lets the
execution environment either support misaligned loads/stores or trap.
Performing them is deterministic and needs no trap machinery yet. Accesses
that straddle the end of RAM fail entirely and write nothing.
Instruction-address alignment *is* enforced (4 bytes, no C extension): a
taken branch or jump to a misaligned target faults on the branch or jump.

**Wrapping address arithmetic.** Effective addresses, PC increments and
`AUIPC` wrap modulo 2^64, as the ISA specifies; memory bounds checks use
overflow-checked arithmetic and never wrap.

## Testing approach

- Fixture words in `tests/decoder.rs` were worked out by hand from the spec's
  format figures, so they are an independent check on the decoder.
- `tests/common` has an encoder that scatters immediate bits with its own
  code. The sweeps decode each word, compare it with a riscv-opcodes-style
  MASK/MATCH table of all 52 RV64I instructions, and re-encode it: it must
  produce the original word (FENCE's ignored fields excepted). About 4.4
  million words are checked, including every opcode × funct3 × funct7
  combination.
- Execution tests check architectural effects (register values, memory
  bytes, PC, retired count, execution state), including integer boundaries,
  maximum and over-range shift amounts, sign extension, little-endian layout,
  bounds faults with no side effects, and misaligned control transfers.

## Known limitations

- One flat RAM region; no MMIO or device bus (later milestones).
- Instruction fetch reads 32 bits at once; it would need to fetch 16-bit
  parcels if the C extension were added.
- Bit-manipulation (Zb*) and hypervisor encodings in the base opcodes are
  reported as `Illegal`, not `Unsupported`.

## License

Released under the [MIT License](LICENSE).
