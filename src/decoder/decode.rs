//! Translation of raw 32-bit words into [`DecodedInstruction`]s.
//!
//! Decoding is a pure function of the word. It proceeds in three steps:
//!
//! 1. the length encoding must select a 32-bit instruction;
//! 2. the major opcode is classified ([`Opcode::classify`]);
//! 3. a per-opcode function validates the remaining fields and builds the
//!    [`Instruction`].
//!
//! Every field combination not explicitly accepted is rejected. Nothing
//! falls through to a default instruction.

use super::error::{DecodeError, DecodeErrorKind, Extension, IllegalEncoding};
use super::formats::{self, BType, Fields, IType, JType, RType, SType, UType, bits};
use super::instruction::{
    AluImmOp, AluOp, BranchCondition, DecodedInstruction, FenceMode, FenceSet, Instruction, LoadOp,
    ShiftOp, StoreOp, WordOp,
};
use super::opcode::{InstructionLength, Opcode};

/// `funct7` of the base `OP`/`OP-32` encodings and of `SLLIW`/`SRLIW`.
const FUNCT7_BASE: u8 = 0b000_0000;
/// `funct7` with `inst[30]` set: `SUB`, `SRA`, `SUBW`, `SRAW`, `SRAIW`.
const FUNCT7_ALTERNATE: u8 = 0b010_0000;
/// `funct7` of the RV64M multiply/divide instructions.
const FUNCT7_MULDIV: u8 = 0b000_0001;

/// `inst[31:26]` of `SLLI`/`SRLI`. RV64 shifts use a 6-bit `shamt` in
/// `inst[25:20]`, leaving six bits above it.
const FUNCT6_SHIFT_LOGICAL: u32 = 0b00_0000;
/// `inst[31:26]` of `SRAI`.
const FUNCT6_SHIFT_ARITHMETIC: u32 = 0b01_0000;

/// `funct3` of `FENCE` within `MISC-MEM`.
const FUNCT3_FENCE: u8 = 0b000;
/// `funct3` of `FENCE.I` (Zifencei).
const FUNCT3_FENCE_I: u8 = 0b001;
/// `fm` field value of `FENCE.TSO`.
const FENCE_MODE_TSO: u32 = 0b1000;

/// `funct3` of the `SYSTEM` instructions that are not CSR accesses.
const FUNCT3_PRIV: u8 = 0b000;
/// The one `SYSTEM` `funct3` that neither the base ISA nor Zicsr assigns.
const FUNCT3_SYSTEM_RESERVED: u8 = 0b100;

/// `inst[31:20]` (funct12) values of the `funct3 == 0` `SYSTEM` instructions.
const FUNCT12_ECALL: u32 = 0x000;
const FUNCT12_EBREAK: u32 = 0x001;
const FUNCT12_SRET: u32 = 0x102;
const FUNCT12_WFI: u32 = 0x105;
const FUNCT12_MRET: u32 = 0x302;
/// `funct7` of `SFENCE.VMA`, whose `rs1`/`rs2` are operands.
const FUNCT7_SFENCE_VMA: u8 = 0b000_1001;

/// Decodes one 32-bit instruction word.
///
/// The word is interpreted as the little-endian value fetched from memory,
/// so `inst[1:0]` is the lowest two bits of `raw`.
///
/// # Errors
///
/// Returns a [`DecodeError`] that classifies the word as either illegal or
/// belonging to an unsupported extension.
pub fn decode(raw: u32) -> Result<DecodedInstruction, DecodeError> {
    decode_word(raw).map_err(|kind| DecodeError::new(raw, kind))
}

fn decode_word(raw: u32) -> Result<DecodedInstruction, DecodeErrorKind> {
    check_length(raw)?;
    let opcode = Opcode::classify(formats::opcode(raw))?;
    let instruction = match opcode {
        Opcode::Load => decode_load(IType::from_raw(raw))?,
        Opcode::Store => decode_store(SType::from_raw(raw))?,
        Opcode::OpImm => decode_op_imm(raw)?,
        Opcode::OpImm32 => decode_op_imm_32(raw)?,
        Opcode::Op => decode_op(RType::from_raw(raw))?,
        Opcode::Op32 => decode_op_32(RType::from_raw(raw))?,
        Opcode::Branch => decode_branch(BType::from_raw(raw))?,
        Opcode::Jalr => decode_jalr(IType::from_raw(raw))?,
        Opcode::Jal => {
            let j = JType::from_raw(raw);
            Instruction::Jal {
                rd: j.rd,
                offset: j.imm,
            }
        }
        Opcode::Lui => {
            let u = UType::from_raw(raw);
            Instruction::Lui {
                rd: u.rd,
                imm: u.imm,
            }
        }
        Opcode::Auipc => {
            let u = UType::from_raw(raw);
            Instruction::Auipc {
                rd: u.rd,
                imm: u.imm,
            }
        }
        Opcode::MiscMem => decode_misc_mem(raw)?,
        Opcode::System => decode_system(raw)?,
    };
    let fields = Fields::from_raw(opcode.format(), raw);
    Ok(DecodedInstruction::new(raw, opcode, fields, instruction))
}

const fn illegal(reason: IllegalEncoding) -> DecodeErrorKind {
    DecodeErrorKind::Illegal(reason)
}

const fn unsupported(extension: Extension) -> DecodeErrorKind {
    DecodeErrorKind::Unsupported(extension)
}

/// Accepts only 32-bit encodings.
fn check_length(raw: u32) -> Result<(), DecodeErrorKind> {
    // The first parcel is the low half-word of the little-endian fetch.
    let first_parcel = raw as u16;
    match InstructionLength::from_first_parcel(first_parcel) {
        InstructionLength::Standard32 => Ok(()),
        InstructionLength::Compressed16 if first_parcel == 0 => {
            Err(illegal(IllegalEncoding::ZeroInstruction))
        }
        InstructionLength::Compressed16 => Err(unsupported(Extension::Compressed)),
        longer => Err(illegal(IllegalEncoding::ReservedLength(longer))),
    }
}

fn decode_load(i: IType) -> Result<Instruction, DecodeErrorKind> {
    let op = match i.funct3 {
        0b000 => LoadOp::Lb,
        0b001 => LoadOp::Lh,
        0b010 => LoadOp::Lw,
        0b011 => LoadOp::Ld,
        0b100 => LoadOp::Lbu,
        0b101 => LoadOp::Lhu,
        0b110 => LoadOp::Lwu,
        // 0b111 would be LDU, which exists only in RV128.
        _ => return Err(illegal(IllegalEncoding::ReservedFunct3)),
    };
    Ok(Instruction::Load {
        op,
        rd: i.rd,
        rs1: i.rs1,
        offset: i.imm,
    })
}

fn decode_store(s: SType) -> Result<Instruction, DecodeErrorKind> {
    let op = match s.funct3 {
        0b000 => StoreOp::Sb,
        0b001 => StoreOp::Sh,
        0b010 => StoreOp::Sw,
        0b011 => StoreOp::Sd,
        _ => return Err(illegal(IllegalEncoding::ReservedFunct3)),
    };
    Ok(Instruction::Store {
        op,
        rs1: s.rs1,
        rs2: s.rs2,
        offset: s.imm,
    })
}

fn decode_op_imm(raw: u32) -> Result<Instruction, DecodeErrorKind> {
    let i = IType::from_raw(raw);
    let op = match i.funct3 {
        0b000 => AluImmOp::Add,
        0b010 => AluImmOp::Slt,
        0b011 => AluImmOp::Sltu,
        0b100 => AluImmOp::Xor,
        0b110 => AluImmOp::Or,
        0b111 => AluImmOp::And,
        0b001 | 0b101 => return decode_shift_imm(raw, i),
        // All eight values of the 3-bit field are matched above; this arm
        // exists so that no value can ever be accepted by default.
        _ => return Err(illegal(IllegalEncoding::ReservedFunct3)),
    };
    Ok(Instruction::OpImm {
        op,
        rd: i.rd,
        rs1: i.rs1,
        imm: i.imm,
    })
}

/// Decodes `SLLI`/`SRLI`/`SRAI`: `inst[31:26]` selects the shift and
/// `inst[25:20]` is the 6-bit shift amount.
fn decode_shift_imm(raw: u32, i: IType) -> Result<Instruction, DecodeErrorKind> {
    let funct6 = bits(raw, 31, 26);
    let op = match (i.funct3, funct6) {
        (0b001, FUNCT6_SHIFT_LOGICAL) => ShiftOp::Sll,
        (0b101, FUNCT6_SHIFT_LOGICAL) => ShiftOp::Srl,
        (0b101, FUNCT6_SHIFT_ARITHMETIC) => ShiftOp::Sra,
        _ => return Err(illegal(IllegalEncoding::ReservedShiftEncoding)),
    };
    Ok(Instruction::ShiftImm {
        op,
        rd: i.rd,
        rs1: i.rs1,
        shamt: bits(raw, 25, 20) as u8,
    })
}

fn decode_op_imm_32(raw: u32) -> Result<Instruction, DecodeErrorKind> {
    let i = IType::from_raw(raw);
    match i.funct3 {
        0b000 => Ok(Instruction::AddImmWord {
            rd: i.rd,
            rs1: i.rs1,
            imm: i.imm,
        }),
        0b001 | 0b101 => decode_shift_imm_32(raw, i),
        _ => Err(illegal(IllegalEncoding::ReservedFunct3)),
    }
}

/// Decodes `SLLIW`/`SRLIW`/`SRAIW`: `inst[31:25]` selects the shift and
/// `inst[24:20]` is the 5-bit shift amount. Encodings with `inst[25]`
/// (`shamt[5]`) set are reserved, which the `funct7` match rejects.
fn decode_shift_imm_32(raw: u32, i: IType) -> Result<Instruction, DecodeErrorKind> {
    let op = match (i.funct3, formats::funct7(raw)) {
        (0b001, FUNCT7_BASE) => ShiftOp::Sll,
        (0b101, FUNCT7_BASE) => ShiftOp::Srl,
        (0b101, FUNCT7_ALTERNATE) => ShiftOp::Sra,
        _ => return Err(illegal(IllegalEncoding::ReservedShiftEncoding)),
    };
    Ok(Instruction::ShiftImmWord {
        op,
        rd: i.rd,
        rs1: i.rs1,
        shamt: bits(raw, 24, 20) as u8,
    })
}

fn decode_op(r: RType) -> Result<Instruction, DecodeErrorKind> {
    let op = match (r.funct7, r.funct3) {
        (FUNCT7_BASE, 0b000) => AluOp::Add,
        (FUNCT7_ALTERNATE, 0b000) => AluOp::Sub,
        (FUNCT7_BASE, 0b001) => AluOp::Sll,
        (FUNCT7_BASE, 0b010) => AluOp::Slt,
        (FUNCT7_BASE, 0b011) => AluOp::Sltu,
        (FUNCT7_BASE, 0b100) => AluOp::Xor,
        (FUNCT7_BASE, 0b101) => AluOp::Srl,
        (FUNCT7_ALTERNATE, 0b101) => AluOp::Sra,
        (FUNCT7_BASE, 0b110) => AluOp::Or,
        (FUNCT7_BASE, 0b111) => AluOp::And,
        // MUL, MULH, MULHSU, MULHU, DIV, DIVU, REM, REMU use every funct3.
        (FUNCT7_MULDIV, _) => return Err(unsupported(Extension::MultiplyDivide)),
        // Every funct3 is assigned in OP, so the mismatch is in funct7.
        _ => return Err(illegal(IllegalEncoding::ReservedFunct7)),
    };
    Ok(Instruction::Op {
        op,
        rd: r.rd,
        rs1: r.rs1,
        rs2: r.rs2,
    })
}

fn decode_op_32(r: RType) -> Result<Instruction, DecodeErrorKind> {
    let op = match (r.funct7, r.funct3) {
        (FUNCT7_BASE, 0b000) => WordOp::Add,
        (FUNCT7_ALTERNATE, 0b000) => WordOp::Sub,
        (FUNCT7_BASE, 0b001) => WordOp::Sll,
        (FUNCT7_BASE, 0b101) => WordOp::Srl,
        (FUNCT7_ALTERNATE, 0b101) => WordOp::Sra,
        // MULW, DIVW, DIVUW, REMW, REMUW.
        (FUNCT7_MULDIV, 0b000 | 0b100..=0b111) => {
            return Err(unsupported(Extension::MultiplyDivide));
        }
        (_, 0b000 | 0b001 | 0b101) => return Err(illegal(IllegalEncoding::ReservedFunct7)),
        _ => return Err(illegal(IllegalEncoding::ReservedFunct3)),
    };
    Ok(Instruction::OpWord {
        op,
        rd: r.rd,
        rs1: r.rs1,
        rs2: r.rs2,
    })
}

fn decode_branch(b: BType) -> Result<Instruction, DecodeErrorKind> {
    let cond = match b.funct3 {
        0b000 => BranchCondition::Eq,
        0b001 => BranchCondition::Ne,
        0b100 => BranchCondition::Lt,
        0b101 => BranchCondition::Ge,
        0b110 => BranchCondition::Ltu,
        0b111 => BranchCondition::Geu,
        _ => return Err(illegal(IllegalEncoding::ReservedFunct3)),
    };
    Ok(Instruction::Branch {
        cond,
        rs1: b.rs1,
        rs2: b.rs2,
        offset: b.imm,
    })
}

fn decode_jalr(i: IType) -> Result<Instruction, DecodeErrorKind> {
    if i.funct3 != 0 {
        return Err(illegal(IllegalEncoding::ReservedFunct3));
    }
    Ok(Instruction::Jalr {
        rd: i.rd,
        rs1: i.rs1,
        offset: i.imm,
    })
}

/// Decodes `MISC-MEM`. For `FENCE`, `rd`, `rs1` and reserved `fm`/set
/// combinations are ignored, as the specification requires of base
/// implementations for forward compatibility.
fn decode_misc_mem(raw: u32) -> Result<Instruction, DecodeErrorKind> {
    match formats::funct3(raw) {
        FUNCT3_FENCE => {
            let pred = FenceSet::from_bits(bits(raw, 27, 24) as u8);
            let succ = FenceSet::from_bits(bits(raw, 23, 20) as u8);
            let read_write = FenceSet::from_bits(FenceSet::READ | FenceSet::WRITE);
            let mode = if bits(raw, 31, 28) == FENCE_MODE_TSO
                && pred == read_write
                && succ == read_write
            {
                FenceMode::Tso
            } else {
                FenceMode::Normal
            };
            Ok(Instruction::Fence { mode, pred, succ })
        }
        FUNCT3_FENCE_I => Err(unsupported(Extension::Zifencei)),
        _ => Err(illegal(IllegalEncoding::ReservedFunct3)),
    }
}

fn decode_system(raw: u32) -> Result<Instruction, DecodeErrorKind> {
    let i = IType::from_raw(raw);
    match i.funct3 {
        FUNCT3_PRIV => decode_privileged(raw, i),
        FUNCT3_SYSTEM_RESERVED => Err(illegal(IllegalEncoding::ReservedFunct3)),
        // CSRRW, CSRRS, CSRRC, CSRRWI, CSRRSI, CSRRCI.
        _ => Err(unsupported(Extension::Zicsr)),
    }
}

/// Decodes `SYSTEM` with `funct3 == 0`. `ECALL` and `EBREAK` must match
/// exactly (all other fields zero); known privileged instructions are
/// reported as unsupported; everything else is reserved.
fn decode_privileged(raw: u32, i: IType) -> Result<Instruction, DecodeErrorKind> {
    let funct12 = bits(raw, 31, 20);
    let operands_zero = i.rd.is_zero() && i.rs1.is_zero();
    match funct12 {
        FUNCT12_ECALL if operands_zero => Ok(Instruction::Ecall),
        FUNCT12_EBREAK if operands_zero => Ok(Instruction::Ebreak),
        FUNCT12_SRET | FUNCT12_MRET | FUNCT12_WFI if operands_zero => {
            Err(unsupported(Extension::Privileged))
        }
        _ if formats::funct7(raw) == FUNCT7_SFENCE_VMA && i.rd.is_zero() => {
            Err(unsupported(Extension::Privileged))
        }
        _ => Err(illegal(IllegalEncoding::ReservedSystemEncoding)),
    }
}
