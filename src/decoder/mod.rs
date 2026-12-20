//! M1: the RV64I instruction decoder.
//!
//! [`decode`] turns a 32-bit word into a [`DecodedInstruction`] or a
//! [`DecodeError`]. The decoder is pure and stateless; it knows nothing
//! about the CPU or memory.
//!
//! * [`formats`] extracts fields and immediates for the six base formats.
//! * [`Opcode`] and [`InstructionLength`] classify the low bits.
//! * [`Instruction`] is the semantic representation the executor runs.

mod decode;
mod error;
pub mod formats;
mod instruction;
mod opcode;

pub use decode::decode;
pub use error::{DecodeError, DecodeErrorKind, Extension, IllegalEncoding};
pub use formats::{Fields, Format};
pub use instruction::{
    AluImmOp, AluOp, BranchCondition, DecodedInstruction, FenceMode, FenceSet, Instruction, LoadOp,
    ShiftOp, StoreOp, WordOp,
};
pub use opcode::{InstructionLength, Opcode};

/// Size in bytes of every instruction this decoder accepts. Without the C
/// extension, all RV64I instructions are 32 bits wide.
pub const INSTRUCTION_BYTES: u64 = 4;
