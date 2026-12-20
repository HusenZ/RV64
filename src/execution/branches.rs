//! Conditional branches and unconditional jumps.

use super::arithmetic::sign_extend_immediate;
use super::execute::Control;
use crate::cpu::{INSTRUCTION_ALIGNMENT, Register, RegisterFile};
use crate::decoder::{BranchCondition, INSTRUCTION_BYTES};
use crate::error::ExecutionError;

/// `JALR` clears bit 0 of the computed target.
const JALR_TARGET_MASK: u64 = !1;

/// Evaluates a branch condition.
pub(super) const fn branch_taken(cond: BranchCondition, lhs: u64, rhs: u64) -> bool {
    match cond {
        BranchCondition::Eq => lhs == rhs,
        BranchCondition::Ne => lhs != rhs,
        BranchCondition::Lt => (lhs as i64) < (rhs as i64),
        BranchCondition::Ge => (lhs as i64) >= (rhs as i64),
        BranchCondition::Ltu => lhs < rhs,
        BranchCondition::Geu => lhs >= rhs,
    }
}

/// Executes a conditional branch. A misaligned target only faults if the
/// branch is taken.
pub(super) fn branch(
    pc: u64,
    cond: BranchCondition,
    rs1: Register,
    rs2: Register,
    offset: i32,
    regs: &RegisterFile,
) -> Result<Control, ExecutionError> {
    if !branch_taken(cond, regs.read(rs1), regs.read(rs2)) {
        return Ok(Control::Next);
    }
    let target = pc.wrapping_add(sign_extend_immediate(offset));
    aligned_target(pc, target).map(Control::Jump)
}

/// Executes `JAL`: link `pc + 4` into `rd` and jump `pc + offset`.
pub(super) fn jal(
    pc: u64,
    rd: Register,
    offset: i32,
    regs: &mut RegisterFile,
) -> Result<Control, ExecutionError> {
    let target = aligned_target(pc, pc.wrapping_add(sign_extend_immediate(offset)))?;
    regs.write(rd, link_address(pc));
    Ok(Control::Jump(target))
}

/// Executes `JALR`: jump to `(rs1 + offset) & !1` and link `pc + 4`.
///
/// The target is computed from `rs1` before `rd` is written, so `rd == rs1`
/// behaves as the specification requires.
pub(super) fn jalr(
    pc: u64,
    rd: Register,
    rs1: Register,
    offset: i32,
    regs: &mut RegisterFile,
) -> Result<Control, ExecutionError> {
    let unmasked = regs.read(rs1).wrapping_add(sign_extend_immediate(offset));
    let target = aligned_target(pc, unmasked & JALR_TARGET_MASK)?;
    regs.write(rd, link_address(pc));
    Ok(Control::Jump(target))
}

const fn link_address(pc: u64) -> u64 {
    pc.wrapping_add(INSTRUCTION_BYTES)
}

/// Checks a control-transfer target. The fault is reported on the branch or
/// jump instruction, before it writes anything.
const fn aligned_target(pc: u64, target: u64) -> Result<u64, ExecutionError> {
    if target.is_multiple_of(INSTRUCTION_ALIGNMENT) {
        Ok(target)
    } else {
        Err(ExecutionError::MisalignedInstructionAddress { pc, target })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conditions_at_signed_and_unsigned_boundaries() {
        let min = i64::MIN as u64;
        let max = i64::MAX as u64;
        let neg_one = u64::MAX;

        assert!(branch_taken(BranchCondition::Eq, 7, 7));
        assert!(!branch_taken(BranchCondition::Eq, 7, 8));
        assert!(branch_taken(BranchCondition::Ne, 0, neg_one));

        assert!(branch_taken(BranchCondition::Lt, min, max));
        assert!(branch_taken(BranchCondition::Lt, neg_one, 0));
        assert!(!branch_taken(BranchCondition::Lt, 0, 0));
        assert!(branch_taken(BranchCondition::Ge, 0, 0));
        assert!(branch_taken(BranchCondition::Ge, max, min));

        assert!(!branch_taken(BranchCondition::Ltu, neg_one, 0));
        assert!(branch_taken(BranchCondition::Ltu, max, min));
        assert!(branch_taken(BranchCondition::Geu, neg_one, 0));
        assert!(branch_taken(BranchCondition::Geu, 0, 0));
    }

    #[test]
    fn aligned_target_rejects_non_multiples_of_four() {
        assert_eq!(aligned_target(0, 8), Ok(8));
        assert_eq!(
            aligned_target(0x100, 0x102),
            Err(ExecutionError::MisalignedInstructionAddress {
                pc: 0x100,
                target: 0x102
            })
        );
    }
}
