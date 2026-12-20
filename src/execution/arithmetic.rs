//! Integer ALU semantics.
//!
//! These are pure functions on register values, shared by the
//! register–register and register–immediate forms: the immediate forms pass
//! the sign-extended immediate (or shift amount) as the right operand.

use crate::decoder::{AluOp, WordOp};

/// RV64 shifts use the low six bits of the shift amount (`0..=63`).
const SHIFT_MASK_64: u64 = 0b11_1111;
/// Word shifts use the low five bits of the shift amount (`0..=31`).
const SHIFT_MASK_32: u64 = 0b1_1111;

/// Sign-extends a decoded immediate to a 64-bit register value.
pub(super) const fn sign_extend_immediate(imm: i32) -> u64 {
    imm as i64 as u64
}

/// Sign-extends a 32-bit result to 64 bits, as every `*W` instruction does.
pub(super) const fn sign_extend_word(value: u32) -> u64 {
    value as i32 as i64 as u64
}

/// Sign-extends the low `bits` bits of `value` (`1..=64`).
pub(super) const fn sign_extend(value: u64, bits: u32) -> u64 {
    let unused = u64::BITS - bits;
    (((value << unused) as i64) >> unused) as u64
}

/// Computes a 64-bit ALU operation.
pub(super) const fn alu(op: AluOp, lhs: u64, rhs: u64) -> u64 {
    let shamt = (rhs & SHIFT_MASK_64) as u32;
    match op {
        AluOp::Add => lhs.wrapping_add(rhs),
        AluOp::Sub => lhs.wrapping_sub(rhs),
        AluOp::Sll => lhs << shamt,
        AluOp::Srl => lhs >> shamt,
        AluOp::Sra => ((lhs as i64) >> shamt) as u64,
        AluOp::Slt => ((lhs as i64) < (rhs as i64)) as u64,
        AluOp::Sltu => (lhs < rhs) as u64,
        AluOp::Xor => lhs ^ rhs,
        AluOp::Or => lhs | rhs,
        AluOp::And => lhs & rhs,
    }
}

/// Computes a 32-bit ALU operation on the low halves of the operands and
/// sign-extends the 32-bit result. The upper operand bits never matter.
pub(super) const fn alu_word(op: WordOp, lhs: u64, rhs: u64) -> u64 {
    let lhs = lhs as u32;
    let rhs32 = rhs as u32;
    let shamt = (rhs & SHIFT_MASK_32) as u32;
    let result = match op {
        WordOp::Add => lhs.wrapping_add(rhs32),
        WordOp::Sub => lhs.wrapping_sub(rhs32),
        WordOp::Sll => lhs << shamt,
        WordOp::Srl => lhs >> shamt,
        WordOp::Sra => ((lhs as i32) >> shamt) as u32,
    };
    sign_extend_word(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIN: u64 = i64::MIN as u64;
    const MAX: u64 = i64::MAX as u64;
    const NEG_ONE: u64 = u64::MAX;

    #[test]
    fn add_and_sub_wrap_modulo_2_64() {
        assert_eq!(alu(AluOp::Add, MAX, 1), MIN);
        assert_eq!(alu(AluOp::Add, NEG_ONE, 1), 0);
        assert_eq!(alu(AluOp::Sub, 0, 1), NEG_ONE);
        assert_eq!(alu(AluOp::Sub, MIN, 1), MAX);
    }

    #[test]
    fn shifts_use_low_six_bits() {
        assert_eq!(alu(AluOp::Sll, 1, 63), MIN);
        assert_eq!(alu(AluOp::Sll, 1, 64), 1);
        assert_eq!(alu(AluOp::Srl, MIN, 63), 1);
        assert_eq!(alu(AluOp::Sra, MIN, 63), NEG_ONE);
        assert_eq!(alu(AluOp::Sra, MIN, NEG_ONE), NEG_ONE);
        assert_eq!(alu(AluOp::Srl, NEG_ONE, 0x40 | 4), NEG_ONE >> 4);
    }

    #[test]
    fn comparisons_distinguish_signedness() {
        assert_eq!(alu(AluOp::Slt, NEG_ONE, 0), 1);
        assert_eq!(alu(AluOp::Sltu, NEG_ONE, 0), 0);
        assert_eq!(alu(AluOp::Slt, MIN, MAX), 1);
        assert_eq!(alu(AluOp::Sltu, MIN, MAX), 0);
        assert_eq!(alu(AluOp::Slt, 5, 5), 0);
    }

    #[test]
    fn word_ops_sign_extend_32_bit_results() {
        assert_eq!(alu_word(WordOp::Add, 0x7FFF_FFFF, 1), 0xFFFF_FFFF_8000_0000);
        assert_eq!(alu_word(WordOp::Sub, 0, 1), NEG_ONE);
        assert_eq!(alu_word(WordOp::Add, 0xFFFF_FFFF_0000_0001, 0), 1);
        assert_eq!(alu_word(WordOp::Srl, 0x8000_0000, 0), 0xFFFF_FFFF_8000_0000);
        assert_eq!(alu_word(WordOp::Srl, 0x8000_0000, 1), 0x4000_0000);
        assert_eq!(alu_word(WordOp::Sra, 0x8000_0000, 31), NEG_ONE);
        assert_eq!(alu_word(WordOp::Sll, 1, 31), 0xFFFF_FFFF_8000_0000);
        assert_eq!(alu_word(WordOp::Sll, 1, 32), 1);
    }

    #[test]
    fn sign_extension_helpers() {
        assert_eq!(sign_extend(0x80, 8), 0xFFFF_FFFF_FFFF_FF80);
        assert_eq!(sign_extend(0x7F, 8), 0x7F);
        assert_eq!(sign_extend(0x8000, 16), 0xFFFF_FFFF_FFFF_8000);
        assert_eq!(sign_extend(0x8000_0000, 32), 0xFFFF_FFFF_8000_0000);
        assert_eq!(sign_extend(MIN, 64), MIN);
        assert_eq!(sign_extend_immediate(-1), NEG_ONE);
        assert_eq!(sign_extend_immediate(2047), 2047);
        assert_eq!(sign_extend_word(0x8000_0000), 0xFFFF_FFFF_8000_0000);
    }
}
