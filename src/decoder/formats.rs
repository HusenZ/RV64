//! Field layout of the six base instruction formats (R, I, S, B, U, J).
//!
//! Bit positions follow the RISC-V Unprivileged ISA, sections "Base
//! Instruction Formats" and "Immediate Encoding Variants". Field positions
//! are written as `inst[hi:lo]` ranges exactly as the specification states
//! them, so every constant here can be checked against the spec figures.
//!
//! All immediates are sign-extended from `inst[31]`. Each immediate is
//! returned as an `i32`, which holds every RV64I immediate exactly; the
//! executor sign-extends it to 64 bits when it is used.

use crate::cpu::Register;

/// The base instruction formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    /// Register–register: `funct7 | rs2 | rs1 | funct3 | rd | opcode`.
    R,
    /// Short immediate and loads: `imm[11:0] | rs1 | funct3 | rd | opcode`.
    I,
    /// Stores: `imm[11:5] | rs2 | rs1 | funct3 | imm[4:0] | opcode`.
    S,
    /// Conditional branches: S layout with the immediate scrambled for a
    /// 13-bit, 2-byte-aligned offset.
    B,
    /// Upper immediate: `imm[31:12] | rd | opcode`.
    U,
    /// Jumps: U layout with the immediate scrambled for a 21-bit,
    /// 2-byte-aligned offset.
    J,
}

/// Returns `inst[hi:lo]` (inclusive), shifted down to bit 0.
pub(crate) const fn bits(raw: u32, hi: u32, lo: u32) -> u32 {
    let width = hi - lo + 1;
    (raw >> lo) & (u32::MAX >> (u32::BITS - width))
}

/// Returns `inst[pos]`.
const fn bit(raw: u32, pos: u32) -> u32 {
    bits(raw, pos, pos)
}

/// `inst[31]`, the sign bit of every immediate, replicated into all 32 bits
/// (`0` or `-1`). Shifting this left by `n` gives the sign-extension of an
/// immediate whose most significant bit is bit `n`.
const fn sign_fill(raw: u32) -> i32 {
    (raw as i32) >> 31
}

/// Major opcode, `inst[6:0]`.
pub(crate) const fn opcode(raw: u32) -> u8 {
    bits(raw, 6, 0) as u8
}

/// Destination register, `inst[11:7]`.
pub(crate) const fn rd(raw: u32) -> Register {
    Register::from_field(bits(raw, 11, 7))
}

/// `inst[14:12]`.
pub(crate) const fn funct3(raw: u32) -> u8 {
    bits(raw, 14, 12) as u8
}

/// First source register, `inst[19:15]`.
pub(crate) const fn rs1(raw: u32) -> Register {
    Register::from_field(bits(raw, 19, 15))
}

/// Second source register, `inst[24:20]`.
pub(crate) const fn rs2(raw: u32) -> Register {
    Register::from_field(bits(raw, 24, 20))
}

/// `inst[31:25]`.
pub(crate) const fn funct7(raw: u32) -> u8 {
    bits(raw, 31, 25) as u8
}

/// I-immediate: `inst[31:20]`, sign-extended from bit 11.
pub const fn imm_i(raw: u32) -> i32 {
    // An arithmetic shift moves inst[31:20] to [11:0] and sign-extends.
    (raw as i32) >> 20
}

/// S-immediate: `inst[31:25] | inst[11:7]`, sign-extended from bit 11.
pub const fn imm_s(raw: u32) -> i32 {
    (((raw as i32) >> 25) << 5) | (bits(raw, 11, 7) as i32)
}

/// B-immediate: `inst[31] | inst[7] | inst[30:25] | inst[11:8] | 0`,
/// a multiple of two in `-4096..=4094`.
pub const fn imm_b(raw: u32) -> i32 {
    (sign_fill(raw) << 12)
        | ((bit(raw, 7) << 11) as i32)
        | ((bits(raw, 30, 25) << 5) as i32)
        | ((bits(raw, 11, 8) << 1) as i32)
}

/// U-immediate: `inst[31:12]` in place with the low 12 bits zero.
///
/// The `i32` is the 32-bit value the specification describes; RV64 sign
/// extends it to 64 bits when writing `rd`.
pub const fn imm_u(raw: u32) -> i32 {
    (bits(raw, 31, 12) << 12) as i32
}

/// J-immediate: `inst[31] | inst[19:12] | inst[20] | inst[30:21] | 0`,
/// a multiple of two in `-1048576..=1048574`.
pub const fn imm_j(raw: u32) -> i32 {
    (sign_fill(raw) << 20)
        | ((bits(raw, 19, 12) << 12) as i32)
        | ((bit(raw, 20) << 11) as i32)
        | ((bits(raw, 30, 21) << 1) as i32)
}

/// Fields of an R-type instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RType {
    /// Destination register.
    pub rd: Register,
    /// `inst[14:12]`.
    pub funct3: u8,
    /// First source register.
    pub rs1: Register,
    /// Second source register.
    pub rs2: Register,
    /// `inst[31:25]`.
    pub funct7: u8,
}

impl RType {
    /// Extracts the R-type fields of `raw`.
    pub const fn from_raw(raw: u32) -> Self {
        Self {
            rd: rd(raw),
            funct3: funct3(raw),
            rs1: rs1(raw),
            rs2: rs2(raw),
            funct7: funct7(raw),
        }
    }
}

/// Fields of an I-type instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IType {
    /// Destination register.
    pub rd: Register,
    /// `inst[14:12]`.
    pub funct3: u8,
    /// Source register.
    pub rs1: Register,
    /// Sign-extended 12-bit immediate.
    pub imm: i32,
}

impl IType {
    /// Extracts the I-type fields of `raw`.
    pub const fn from_raw(raw: u32) -> Self {
        Self {
            rd: rd(raw),
            funct3: funct3(raw),
            rs1: rs1(raw),
            imm: imm_i(raw),
        }
    }
}

/// Fields of an S-type instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SType {
    /// `inst[14:12]`.
    pub funct3: u8,
    /// Base address register.
    pub rs1: Register,
    /// Data register.
    pub rs2: Register,
    /// Sign-extended 12-bit immediate.
    pub imm: i32,
}

impl SType {
    /// Extracts the S-type fields of `raw`.
    pub const fn from_raw(raw: u32) -> Self {
        Self {
            funct3: funct3(raw),
            rs1: rs1(raw),
            rs2: rs2(raw),
            imm: imm_s(raw),
        }
    }
}

/// Fields of a B-type instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BType {
    /// `inst[14:12]`.
    pub funct3: u8,
    /// First compared register.
    pub rs1: Register,
    /// Second compared register.
    pub rs2: Register,
    /// Sign-extended, even branch offset relative to the branch's address.
    pub imm: i32,
}

impl BType {
    /// Extracts the B-type fields of `raw`.
    pub const fn from_raw(raw: u32) -> Self {
        Self {
            funct3: funct3(raw),
            rs1: rs1(raw),
            rs2: rs2(raw),
            imm: imm_b(raw),
        }
    }
}

/// Fields of a U-type instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct UType {
    /// Destination register.
    pub rd: Register,
    /// `inst[31:12] << 12`.
    pub imm: i32,
}

impl UType {
    /// Extracts the U-type fields of `raw`.
    pub const fn from_raw(raw: u32) -> Self {
        Self {
            rd: rd(raw),
            imm: imm_u(raw),
        }
    }
}

/// Fields of a J-type instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct JType {
    /// Link register.
    pub rd: Register,
    /// Sign-extended, even jump offset relative to the jump's address.
    pub imm: i32,
}

impl JType {
    /// Extracts the J-type fields of `raw`.
    pub const fn from_raw(raw: u32) -> Self {
        Self {
            rd: rd(raw),
            imm: imm_j(raw),
        }
    }
}

/// The format-level view of an instruction: its fields as laid out by its
/// format, before any semantic interpretation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fields {
    /// R-type fields.
    R(RType),
    /// I-type fields.
    I(IType),
    /// S-type fields.
    S(SType),
    /// B-type fields.
    B(BType),
    /// U-type fields.
    U(UType),
    /// J-type fields.
    J(JType),
}

impl Fields {
    /// Extracts the fields of `raw` according to `format`.
    pub const fn from_raw(format: Format, raw: u32) -> Self {
        match format {
            Format::R => Self::R(RType::from_raw(raw)),
            Format::I => Self::I(IType::from_raw(raw)),
            Format::S => Self::S(SType::from_raw(raw)),
            Format::B => Self::B(BType::from_raw(raw)),
            Format::U => Self::U(UType::from_raw(raw)),
            Format::J => Self::J(JType::from_raw(raw)),
        }
    }

    /// The format these fields were extracted with.
    pub const fn format(&self) -> Format {
        match self {
            Self::R(_) => Format::R,
            Self::I(_) => Format::I,
            Self::S(_) => Format::S,
            Self::B(_) => Format::B,
            Self::U(_) => Format::U,
            Self::J(_) => Format::J,
        }
    }

    /// `rd`, for formats that have one (R, I, U, J).
    pub const fn rd(&self) -> Option<Register> {
        match self {
            Self::R(f) => Some(f.rd),
            Self::I(f) => Some(f.rd),
            Self::U(f) => Some(f.rd),
            Self::J(f) => Some(f.rd),
            Self::S(_) | Self::B(_) => None,
        }
    }

    /// `rs1`, for formats that have one (R, I, S, B).
    pub const fn rs1(&self) -> Option<Register> {
        match self {
            Self::R(f) => Some(f.rs1),
            Self::I(f) => Some(f.rs1),
            Self::S(f) => Some(f.rs1),
            Self::B(f) => Some(f.rs1),
            Self::U(_) | Self::J(_) => None,
        }
    }

    /// `rs2`, for formats that have one (R, S, B).
    pub const fn rs2(&self) -> Option<Register> {
        match self {
            Self::R(f) => Some(f.rs2),
            Self::S(f) => Some(f.rs2),
            Self::B(f) => Some(f.rs2),
            Self::I(_) | Self::U(_) | Self::J(_) => None,
        }
    }

    /// `funct3`, for formats that have one (R, I, S, B).
    pub const fn funct3(&self) -> Option<u8> {
        match self {
            Self::R(f) => Some(f.funct3),
            Self::I(f) => Some(f.funct3),
            Self::S(f) => Some(f.funct3),
            Self::B(f) => Some(f.funct3),
            Self::U(_) | Self::J(_) => None,
        }
    }

    /// `funct7`, which only the R format has.
    pub const fn funct7(&self) -> Option<u8> {
        match self {
            Self::R(f) => Some(f.funct7),
            _ => None,
        }
    }

    /// The sign-extended immediate, for every format except R.
    pub const fn imm(&self) -> Option<i32> {
        match self {
            Self::R(_) => None,
            Self::I(f) => Some(f.imm),
            Self::S(f) => Some(f.imm),
            Self::B(f) => Some(f.imm),
            Self::U(f) => Some(f.imm),
            Self::J(f) => Some(f.imm),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_extracts_inclusive_ranges() {
        assert_eq!(bits(0xDEAD_BEEF, 31, 0), 0xDEAD_BEEF);
        assert_eq!(bits(0xDEAD_BEEF, 31, 28), 0xD);
        assert_eq!(bits(0xDEAD_BEEF, 3, 0), 0xF);
        assert_eq!(bits(0x8000_0000, 31, 31), 1);
    }

    #[test]
    fn register_fields_come_from_their_spec_positions() {
        // add x31, x30, x29 = funct7 0 | rs2 29 | rs1 30 | funct3 0 | rd 31 | OP
        let raw = (29 << 20) | (30 << 15) | (31 << 7) | 0b011_0011;
        let r = RType::from_raw(raw);
        assert_eq!(r.rd.index(), 31);
        assert_eq!(r.rs1.index(), 30);
        assert_eq!(r.rs2.index(), 29);
        assert_eq!(r.funct3, 0);
        assert_eq!(r.funct7, 0);
    }

    #[test]
    fn i_immediate_bounds_and_sign_extension() {
        assert_eq!(imm_i(0x7FF0_0013), 2047);
        assert_eq!(imm_i(0x8000_0013), -2048);
        assert_eq!(imm_i(0xFFF0_0013), -1);
        assert_eq!(imm_i(0x0010_0013), 1);
    }

    #[test]
    fn s_immediate_joins_both_halves() {
        assert_eq!(imm_s(0x7E00_0FA3), 2047);
        assert_eq!(imm_s(0x8000_0023), -2048);
        // sw a0, -20(s0)
        assert_eq!(imm_s(0xFEA4_2623), -20);
        // sd ra, 8(sp)
        assert_eq!(imm_s(0x0011_3423), 8);
    }

    #[test]
    fn b_immediate_reassembles_scrambled_bits() {
        assert_eq!(imm_b(0x7E00_0FE3), 4094);
        assert_eq!(imm_b(0x8000_0063), -4096);
        // bne a0, a1, -4
        assert_eq!(imm_b(0xFEB5_1EE3), -4);
        // beq a0, x0, 8
        assert_eq!(imm_b(0x0005_0463), 8);
        // Only inst[7] set: imm[11].
        assert_eq!(imm_b(0x0000_0080 | 0x63), 2048);
        // Only inst[8] set: imm[1], the smallest possible offset.
        assert_eq!(imm_b(0x0000_0100 | 0x63), 2);
    }

    #[test]
    fn u_immediate_keeps_upper_bits_in_place() {
        assert_eq!(imm_u(0x1234_5537), 0x1234_5000);
        assert_eq!(imm_u(0x8000_0037), i32::MIN);
        assert_eq!(imm_u(0xFFFF_F037), -4096);
    }

    #[test]
    fn j_immediate_reassembles_scrambled_bits() {
        assert_eq!(imm_j(0x7FFF_F06F), 1_048_574);
        assert_eq!(imm_j(0x8000_006F), -1_048_576);
        // jal x0, -4
        assert_eq!(imm_j(0xFFDF_F06F), -4);
        // Only inst[20] set: imm[11].
        assert_eq!(imm_j(0x0010_006F), 2048);
        // Only inst[21] set: imm[1].
        assert_eq!(imm_j(0x0020_006F), 2);
        // Only inst[12] set: imm[12].
        assert_eq!(imm_j(0x0000_106F), 4096);
    }

    #[test]
    fn fields_accessors_follow_the_format() {
        let s = Fields::from_raw(Format::S, 0x0011_3423);
        assert_eq!(s.format(), Format::S);
        assert_eq!(s.rd(), None);
        assert_eq!(s.rs1().map(Register::index), Some(2));
        assert_eq!(s.rs2().map(Register::index), Some(1));
        assert_eq!(s.funct3(), Some(0b011));
        assert_eq!(s.funct7(), None);
        assert_eq!(s.imm(), Some(8));

        let u = Fields::from_raw(Format::U, 0x1234_5537);
        assert_eq!(u.rd().map(Register::index), Some(10));
        assert_eq!(u.rs1(), None);
        assert_eq!(u.funct3(), None);

        let r = Fields::from_raw(Format::R, 0x4020_81B3);
        assert_eq!(r.funct7(), Some(0b010_0000));
        assert_eq!(r.imm(), None);
    }
}
