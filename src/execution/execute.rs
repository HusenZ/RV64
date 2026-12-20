//! Dispatch from decoded instructions to their family handlers.

use super::arithmetic::{alu, alu_word, sign_extend_immediate};
use super::{branches, loads_stores};
use crate::cpu::RegisterFile;
use crate::decoder::{Instruction, WordOp};
use crate::error::ExecutionError;
use crate::memory::Memory;

/// What the CPU must do with the program counter after an instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Control {
    /// Continue with the next sequential instruction.
    Next,
    /// Continue at this (already alignment-checked) address.
    Jump(u64),
    /// Stop for an `ECALL`, leaving `pc` on it.
    EnvironmentCall,
    /// Stop for an `EBREAK`, leaving `pc` on it.
    Breakpoint,
}

/// Executes one instruction located at `pc`.
pub(crate) fn execute(
    instruction: &Instruction,
    pc: u64,
    regs: &mut RegisterFile,
    memory: &mut Memory,
) -> Result<Control, ExecutionError> {
    match *instruction {
        Instruction::Op { op, rd, rs1, rs2 } => {
            regs.write(rd, alu(op, regs.read(rs1), regs.read(rs2)));
        }
        Instruction::OpImm { op, rd, rs1, imm } => {
            regs.write(
                rd,
                alu(op.into(), regs.read(rs1), sign_extend_immediate(imm)),
            );
        }
        Instruction::ShiftImm { op, rd, rs1, shamt } => {
            regs.write(rd, alu(op.into(), regs.read(rs1), u64::from(shamt)));
        }
        Instruction::OpWord { op, rd, rs1, rs2 } => {
            regs.write(rd, alu_word(op, regs.read(rs1), regs.read(rs2)));
        }
        Instruction::AddImmWord { rd, rs1, imm } => {
            let sum = alu_word(WordOp::Add, regs.read(rs1), sign_extend_immediate(imm));
            regs.write(rd, sum);
        }
        Instruction::ShiftImmWord { op, rd, rs1, shamt } => {
            regs.write(rd, alu_word(op.into(), regs.read(rs1), u64::from(shamt)));
        }
        Instruction::Lui { rd, imm } => regs.write(rd, sign_extend_immediate(imm)),
        Instruction::Auipc { rd, imm } => {
            regs.write(rd, pc.wrapping_add(sign_extend_immediate(imm)));
        }
        Instruction::Jal { rd, offset } => return branches::jal(pc, rd, offset, regs),
        Instruction::Jalr { rd, rs1, offset } => return branches::jalr(pc, rd, rs1, offset, regs),
        Instruction::Branch {
            cond,
            rs1,
            rs2,
            offset,
        } => return branches::branch(pc, cond, rs1, rs2, offset, regs),
        Instruction::Load {
            op,
            rd,
            rs1,
            offset,
        } => loads_stores::load(pc, op, rd, rs1, offset, regs, memory)?,
        Instruction::Store {
            op,
            rs1,
            rs2,
            offset,
        } => loads_stores::store(pc, op, rs1, rs2, offset, regs, memory)?,
        // This emulator models a single hart that performs every memory
        // access in program order with no caches or buffers, so all
        // orderings a FENCE could request already hold. Completing it
        // without further action is the exact architectural behaviour.
        Instruction::Fence { .. } => {}
        Instruction::Ecall => return Ok(Control::EnvironmentCall),
        Instruction::Ebreak => return Ok(Control::Breakpoint),
    }
    Ok(Control::Next)
}
