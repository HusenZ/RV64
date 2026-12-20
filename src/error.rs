//! The execution error model.
//!
//! Each variant corresponds to the architectural exception it will become
//! once traps exist (M3): the emulator stops and reports it instead of
//! vectoring to a handler. Every error is *precise*: when a step fails, no
//! register, memory location or the program counter has been modified.

use std::error::Error;
use std::fmt;

use crate::decoder::DecodeError;
use crate::memory::MemoryError;

/// Why an instruction could not be executed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExecutionError {
    /// The program counter, or the target of a taken branch or jump, is not
    /// aligned to [`INSTRUCTION_ALIGNMENT`](crate::cpu::INSTRUCTION_ALIGNMENT)
    /// (instruction-address-misaligned). For branches and jumps the error is
    /// reported on the branch or jump itself, as the specification requires.
    MisalignedInstructionAddress {
        /// Address of the instruction that raised the error.
        pc: u64,
        /// The misaligned address.
        target: u64,
    },
    /// The instruction could not be fetched (instruction access fault).
    InstructionAccessFault {
        /// Address of the fetch.
        pc: u64,
        /// The underlying memory error.
        source: MemoryError,
    },
    /// The fetched word is illegal or belongs to an unsupported extension
    /// (illegal-instruction).
    InvalidInstruction {
        /// Address of the instruction.
        pc: u64,
        /// The decoder's classification.
        source: DecodeError,
    },
    /// A load accessed memory outside RAM (load access fault).
    LoadAccessFault {
        /// Address of the load instruction.
        pc: u64,
        /// The underlying memory error, carrying the effective address.
        source: MemoryError,
    },
    /// A store accessed memory outside RAM (store/AMO access fault).
    StoreAccessFault {
        /// Address of the store instruction.
        pc: u64,
        /// The underlying memory error, carrying the effective address.
        source: MemoryError,
    },
    /// `step` or `run` was called while the CPU is stopped. Inspect
    /// [`Cpu::state`](crate::cpu::Cpu::state) and call
    /// [`Cpu::resume`](crate::cpu::Cpu::resume) to continue.
    NotRunning,
}

impl ExecutionError {
    /// Address of the instruction that failed, if the error has one.
    pub const fn pc(&self) -> Option<u64> {
        match self {
            Self::MisalignedInstructionAddress { pc, .. }
            | Self::InstructionAccessFault { pc, .. }
            | Self::InvalidInstruction { pc, .. }
            | Self::LoadAccessFault { pc, .. }
            | Self::StoreAccessFault { pc, .. } => Some(*pc),
            Self::NotRunning => None,
        }
    }
}

impl fmt::Display for ExecutionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MisalignedInstructionAddress { pc, target } => write!(
                f,
                "misaligned instruction address {target:#x} (instruction at {pc:#x})"
            ),
            Self::InstructionAccessFault { pc, source } => {
                write!(f, "instruction fetch at {pc:#x} failed: {source}")
            }
            Self::InvalidInstruction { pc, source } => write!(f, "at {pc:#x}: {source}"),
            Self::LoadAccessFault { pc, source } => {
                write!(f, "load at {pc:#x} failed: {source}")
            }
            Self::StoreAccessFault { pc, source } => {
                write!(f, "store at {pc:#x} failed: {source}")
            }
            Self::NotRunning => f.write_str("the CPU is stopped"),
        }
    }
}

impl Error for ExecutionError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::InstructionAccessFault { source, .. }
            | Self::LoadAccessFault { source, .. }
            | Self::StoreAccessFault { source, .. } => Some(source),
            Self::InvalidInstruction { source, .. } => Some(source),
            Self::MisalignedInstructionAddress { .. } | Self::NotRunning => None,
        }
    }
}
