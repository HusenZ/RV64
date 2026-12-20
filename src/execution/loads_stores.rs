//! Loads and stores.
//!
//! The effective address is `rs1 + sign_extend(offset)`, computed modulo
//! 2^64. A failing access leaves every register and memory byte unchanged.

use super::arithmetic::{sign_extend, sign_extend_immediate};
use crate::cpu::{Register, RegisterFile};
use crate::decoder::{LoadOp, StoreOp};
use crate::error::ExecutionError;
use crate::memory::{AccessWidth, Memory};

/// How a loaded value is widened to 64 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Extend {
    Sign,
    Zero,
}

const fn load_shape(op: LoadOp) -> (AccessWidth, Extend) {
    match op {
        LoadOp::Lb => (AccessWidth::Byte, Extend::Sign),
        LoadOp::Lh => (AccessWidth::Half, Extend::Sign),
        LoadOp::Lw => (AccessWidth::Word, Extend::Sign),
        // A 64-bit load fills the register; the extension is irrelevant.
        LoadOp::Ld => (AccessWidth::Double, Extend::Zero),
        LoadOp::Lbu => (AccessWidth::Byte, Extend::Zero),
        LoadOp::Lhu => (AccessWidth::Half, Extend::Zero),
        LoadOp::Lwu => (AccessWidth::Word, Extend::Zero),
    }
}

const fn store_width(op: StoreOp) -> AccessWidth {
    match op {
        StoreOp::Sb => AccessWidth::Byte,
        StoreOp::Sh => AccessWidth::Half,
        StoreOp::Sw => AccessWidth::Word,
        StoreOp::Sd => AccessWidth::Double,
    }
}

const fn effective_address(base: u64, offset: i32) -> u64 {
    base.wrapping_add(sign_extend_immediate(offset))
}

/// Executes a load.
pub(super) fn load(
    pc: u64,
    op: LoadOp,
    rd: Register,
    rs1: Register,
    offset: i32,
    regs: &mut RegisterFile,
    memory: &Memory,
) -> Result<(), ExecutionError> {
    let (width, extend) = load_shape(op);
    let address = effective_address(regs.read(rs1), offset);
    let raw = memory
        .read(address, width)
        .map_err(|source| ExecutionError::LoadAccessFault { pc, source })?;
    let value = match extend {
        Extend::Sign => sign_extend(raw, width.bits()),
        Extend::Zero => raw,
    };
    regs.write(rd, value);
    Ok(())
}

/// Executes a store of the low bits of `rs2`.
pub(super) fn store(
    pc: u64,
    op: StoreOp,
    rs1: Register,
    rs2: Register,
    offset: i32,
    regs: &RegisterFile,
    memory: &mut Memory,
) -> Result<(), ExecutionError> {
    let address = effective_address(regs.read(rs1), offset);
    memory
        .write(address, store_width(op), regs.read(rs2))
        .map_err(|source| ExecutionError::StoreAccessFault { pc, source })
}
