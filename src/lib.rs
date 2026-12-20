//! # rv64emu
//!
//! A deterministic RISC-V RV64 emulator core, built milestone by milestone.
//! This crate currently implements:
//!
//! * **M1** — a decoder for 32-bit RV64I instructions ([`decoder`]).
//! * **M2** — the RV64I execution core: hart state ([`cpu`]), flat
//!   little-endian physical memory ([`memory`]) and instruction semantics.
//!
//! Later milestones (the M and A extensions, privilege modes, CSRs, traps,
//! Sv39, ELF loading, devices) are deliberately absent. Encodings that
//! belong to them are reported as
//! [`DecodeErrorKind::Unsupported`](decoder::DecodeErrorKind::Unsupported),
//! never guessed at or treated as no-ops.
//!
//! ## Layering
//!
//! ```text
//! decoder   raw u32 -> DecodedInstruction            (pure, no CPU state)
//! memory    bounds-checked little-endian RAM
//! execution Instruction semantics on registers + memory
//! cpu       fetch -> decode -> execute -> commit PC, execution state
//! ```
//!
//! ## Example
//!
//! ```
//! use rv64emu::{Cpu, Memory, Register, RunExit};
//!
//! let mut memory = Memory::new(0x8000_0000, 4096)?;
//! memory.write_u32(0x8000_0000, 0x02a0_0513)?; // addi a0, zero, 42
//! memory.write_u32(0x8000_0004, 0x0000_0073)?; // ecall
//!
//! let mut cpu = Cpu::new(memory, 0x8000_0000);
//! assert_eq!(cpu.run(100)?, RunExit::EnvironmentCall);
//! assert_eq!(cpu.register(Register::new(10).unwrap()), 42);
//! assert_eq!(cpu.pc(), 0x8000_0004);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod cpu;
pub mod decoder;
pub mod error;
mod execution;
pub mod memory;

pub use cpu::{Cpu, ExecutionState, Register, RegisterFile, RunExit, StepOutcome, StopReason};
pub use decoder::{DecodeError, DecodedInstruction, Instruction, decode};
pub use error::ExecutionError;
pub use memory::{AccessWidth, Memory, MemoryError};
