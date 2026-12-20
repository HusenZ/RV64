//! Structured representation of decoded RV64I instructions.
//!
//! Two views of an instruction are kept:
//!
//! * [`Instruction`] is the semantic view the executor consumes: one variant
//!   per instruction family, operands as validated [`Register`]s and
//!   sign-extended immediates, and operations as small enums. Only encodings
//!   that are legal RV64I can be represented (there is no `SUBI`, no
//!   unsigned `LD`, and so on).
//! * [`DecodedInstruction`] pairs that with the raw word, the major opcode
//!   and the format-level [`Fields`], for tools and tests that need the bit
//!   fields themselves.

use std::fmt;

use super::INSTRUCTION_BYTES;
use super::formats::{Fields, Format};
use super::opcode::{InstructionLength, Opcode};
use crate::cpu::Register;

/// Register–register operations of the `OP` major opcode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AluOp {
    /// `ADD`
    Add,
    /// `SUB`
    Sub,
    /// `SLL`
    Sll,
    /// `SLT` (signed less-than)
    Slt,
    /// `SLTU` (unsigned less-than)
    Sltu,
    /// `XOR`
    Xor,
    /// `SRL`
    Srl,
    /// `SRA`
    Sra,
    /// `OR`
    Or,
    /// `AND`
    And,
}

impl AluOp {
    /// Assembly mnemonic of the register–register form.
    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Sll => "sll",
            Self::Slt => "slt",
            Self::Sltu => "sltu",
            Self::Xor => "xor",
            Self::Srl => "srl",
            Self::Sra => "sra",
            Self::Or => "or",
            Self::And => "and",
        }
    }
}

/// Non-shift register–immediate operations of the `OP-IMM` major opcode.
///
/// There is no subtract-immediate: `ADDI` with a negative immediate is used.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AluImmOp {
    /// `ADDI`
    Add,
    /// `SLTI`
    Slt,
    /// `SLTIU`
    Sltu,
    /// `XORI`
    Xor,
    /// `ORI`
    Or,
    /// `ANDI`
    And,
}

impl AluImmOp {
    /// Assembly mnemonic.
    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::Add => "addi",
            Self::Slt => "slti",
            Self::Sltu => "sltiu",
            Self::Xor => "xori",
            Self::Or => "ori",
            Self::And => "andi",
        }
    }
}

impl From<AluImmOp> for AluOp {
    fn from(op: AluImmOp) -> Self {
        match op {
            AluImmOp::Add => Self::Add,
            AluImmOp::Slt => Self::Slt,
            AluImmOp::Sltu => Self::Sltu,
            AluImmOp::Xor => Self::Xor,
            AluImmOp::Or => Self::Or,
            AluImmOp::And => Self::And,
        }
    }
}

/// Shift operations, used by the shift-by-immediate forms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShiftOp {
    /// Logical left shift.
    Sll,
    /// Logical right shift.
    Srl,
    /// Arithmetic right shift.
    Sra,
}

impl ShiftOp {
    /// Mnemonic of the 64-bit shift-by-immediate (`SLLI`, `SRLI`, `SRAI`).
    pub const fn imm_mnemonic(self) -> &'static str {
        match self {
            Self::Sll => "slli",
            Self::Srl => "srli",
            Self::Sra => "srai",
        }
    }

    /// Mnemonic of the 32-bit shift-by-immediate (`SLLIW`, `SRLIW`, `SRAIW`).
    pub const fn word_imm_mnemonic(self) -> &'static str {
        match self {
            Self::Sll => "slliw",
            Self::Srl => "srliw",
            Self::Sra => "sraiw",
        }
    }
}

impl From<ShiftOp> for AluOp {
    fn from(op: ShiftOp) -> Self {
        match op {
            ShiftOp::Sll => Self::Sll,
            ShiftOp::Srl => Self::Srl,
            ShiftOp::Sra => Self::Sra,
        }
    }
}

impl From<ShiftOp> for WordOp {
    fn from(op: ShiftOp) -> Self {
        match op {
            ShiftOp::Sll => Self::Sll,
            ShiftOp::Srl => Self::Srl,
            ShiftOp::Sra => Self::Sra,
        }
    }
}

/// 32-bit ("word") operations of the `OP-32` major opcode. Each computes a
/// 32-bit result and sign-extends it to 64 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WordOp {
    /// `ADDW`
    Add,
    /// `SUBW`
    Sub,
    /// `SLLW`
    Sll,
    /// `SRLW`
    Srl,
    /// `SRAW`
    Sra,
}

impl WordOp {
    /// Mnemonic of the register–register form.
    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::Add => "addw",
            Self::Sub => "subw",
            Self::Sll => "sllw",
            Self::Srl => "srlw",
            Self::Sra => "sraw",
        }
    }
}

/// Conditions of the conditional branches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BranchCondition {
    /// `BEQ`: equal.
    Eq,
    /// `BNE`: not equal.
    Ne,
    /// `BLT`: signed less-than.
    Lt,
    /// `BGE`: signed greater-or-equal.
    Ge,
    /// `BLTU`: unsigned less-than.
    Ltu,
    /// `BGEU`: unsigned greater-or-equal.
    Geu,
}

impl BranchCondition {
    /// Assembly mnemonic.
    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::Eq => "beq",
            Self::Ne => "bne",
            Self::Lt => "blt",
            Self::Ge => "bge",
            Self::Ltu => "bltu",
            Self::Geu => "bgeu",
        }
    }
}

/// Load instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LoadOp {
    /// `LB`: 8 bits, sign-extended.
    Lb,
    /// `LH`: 16 bits, sign-extended.
    Lh,
    /// `LW`: 32 bits, sign-extended.
    Lw,
    /// `LD`: 64 bits.
    Ld,
    /// `LBU`: 8 bits, zero-extended.
    Lbu,
    /// `LHU`: 16 bits, zero-extended.
    Lhu,
    /// `LWU`: 32 bits, zero-extended.
    Lwu,
}

impl LoadOp {
    /// Assembly mnemonic.
    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::Lb => "lb",
            Self::Lh => "lh",
            Self::Lw => "lw",
            Self::Ld => "ld",
            Self::Lbu => "lbu",
            Self::Lhu => "lhu",
            Self::Lwu => "lwu",
        }
    }
}

/// Store instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StoreOp {
    /// `SB`: low 8 bits.
    Sb,
    /// `SH`: low 16 bits.
    Sh,
    /// `SW`: low 32 bits.
    Sw,
    /// `SD`: all 64 bits.
    Sd,
}

impl StoreOp {
    /// Assembly mnemonic.
    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::Sb => "sb",
            Self::Sh => "sh",
            Self::Sw => "sw",
            Self::Sd => "sd",
        }
    }
}

/// A predecessor or successor set of a `FENCE`: any combination of device
/// input (I), device output (O), memory reads (R) and memory writes (W).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FenceSet(u8);

impl FenceSet {
    /// Device input.
    pub const INPUT: u8 = 0b1000;
    /// Device output.
    pub const OUTPUT: u8 = 0b0100;
    /// Memory reads.
    pub const READ: u8 = 0b0010;
    /// Memory writes.
    pub const WRITE: u8 = 0b0001;
    /// Mask of all four set bits.
    const ALL: u8 = Self::INPUT | Self::OUTPUT | Self::READ | Self::WRITE;

    /// Builds a set from its 4-bit encoding; higher bits are ignored.
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits & Self::ALL)
    }

    /// The 4-bit encoding (`I O R W` from most to least significant).
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Whether the set contains every bit of `flags`.
    pub const fn contains(self, flags: u8) -> bool {
        self.0 & flags == flags
    }
}

impl fmt::Display for FenceSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 == 0 {
            return f.write_str("0");
        }
        for (flag, letter) in [
            (Self::INPUT, 'i'),
            (Self::OUTPUT, 'o'),
            (Self::READ, 'r'),
            (Self::WRITE, 'w'),
        ] {
            if self.contains(flag) {
                write!(f, "{letter}")?;
            }
        }
        Ok(())
    }
}

/// The fence mode (`fm`) of a `FENCE`.
///
/// Per the specification, base implementations treat every reserved `fm`
/// value (and `FENCE.TSO` with sets other than `RW,RW`) as a normal fence,
/// so only these two modes exist after decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FenceMode {
    /// An ordinary fence (`fm = 0000`, or any reserved value).
    Normal,
    /// `FENCE.TSO` (`fm = 1000`, `pred = succ = RW`).
    Tso,
}

/// A decoded RV64I instruction, in a form ready for execution.
///
/// All immediates and offsets are already sign-extended from their encoded
/// width; offsets are relative to the address of the instruction itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Instruction {
    /// Register–register ALU operation (`OP`).
    Op {
        /// The operation.
        op: AluOp,
        /// Destination register.
        rd: Register,
        /// Left operand.
        rs1: Register,
        /// Right operand (shift amount for shifts).
        rs2: Register,
    },
    /// Register–immediate ALU operation other than a shift (`OP-IMM`).
    OpImm {
        /// The operation.
        op: AluImmOp,
        /// Destination register.
        rd: Register,
        /// Left operand.
        rs1: Register,
        /// Sign-extended 12-bit immediate.
        imm: i32,
    },
    /// 64-bit shift by immediate: `SLLI`, `SRLI`, `SRAI`.
    ShiftImm {
        /// The shift.
        op: ShiftOp,
        /// Destination register.
        rd: Register,
        /// Value to shift.
        rs1: Register,
        /// Shift amount, `0..=63`.
        shamt: u8,
    },
    /// 32-bit register–register operation (`OP-32`).
    OpWord {
        /// The operation.
        op: WordOp,
        /// Destination register.
        rd: Register,
        /// Left operand.
        rs1: Register,
        /// Right operand (shift amount for shifts).
        rs2: Register,
    },
    /// `ADDIW`.
    AddImmWord {
        /// Destination register.
        rd: Register,
        /// Left operand.
        rs1: Register,
        /// Sign-extended 12-bit immediate.
        imm: i32,
    },
    /// 32-bit shift by immediate: `SLLIW`, `SRLIW`, `SRAIW`.
    ShiftImmWord {
        /// The shift.
        op: ShiftOp,
        /// Destination register.
        rd: Register,
        /// Value to shift.
        rs1: Register,
        /// Shift amount, `0..=31`.
        shamt: u8,
    },
    /// `LUI`.
    Lui {
        /// Destination register.
        rd: Register,
        /// The U-immediate (`imm[31:12] << 12`).
        imm: i32,
    },
    /// `AUIPC`.
    Auipc {
        /// Destination register.
        rd: Register,
        /// The U-immediate (`imm[31:12] << 12`).
        imm: i32,
    },
    /// `JAL`.
    Jal {
        /// Link register.
        rd: Register,
        /// Even offset in `-1048576..=1048574`.
        offset: i32,
    },
    /// `JALR`.
    Jalr {
        /// Link register.
        rd: Register,
        /// Base register.
        rs1: Register,
        /// Sign-extended 12-bit offset.
        offset: i32,
    },
    /// Conditional branch.
    Branch {
        /// The condition.
        cond: BranchCondition,
        /// First compared register.
        rs1: Register,
        /// Second compared register.
        rs2: Register,
        /// Even offset in `-4096..=4094`.
        offset: i32,
    },
    /// Load.
    Load {
        /// Width and extension.
        op: LoadOp,
        /// Destination register.
        rd: Register,
        /// Base register.
        rs1: Register,
        /// Sign-extended 12-bit offset.
        offset: i32,
    },
    /// Store.
    Store {
        /// Width.
        op: StoreOp,
        /// Base register.
        rs1: Register,
        /// Data register.
        rs2: Register,
        /// Sign-extended 12-bit offset.
        offset: i32,
    },
    /// `FENCE` / `FENCE.TSO`.
    ///
    /// The `rd` and `rs1` fields are reserved for future fine-grained
    /// fences; the specification requires base implementations to ignore
    /// them, so they are not represented.
    Fence {
        /// Fence mode.
        mode: FenceMode,
        /// Predecessor set.
        pred: FenceSet,
        /// Successor set.
        succ: FenceSet,
    },
    /// `ECALL`: request to the execution environment.
    Ecall,
    /// `EBREAK`: breakpoint.
    Ebreak,
}

impl Instruction {
    /// Assembly mnemonic of the instruction.
    pub const fn mnemonic(&self) -> &'static str {
        match self {
            Self::Op { op, .. } => op.mnemonic(),
            Self::OpImm { op, .. } => op.mnemonic(),
            Self::ShiftImm { op, .. } => op.imm_mnemonic(),
            Self::OpWord { op, .. } => op.mnemonic(),
            Self::AddImmWord { .. } => "addiw",
            Self::ShiftImmWord { op, .. } => op.word_imm_mnemonic(),
            Self::Lui { .. } => "lui",
            Self::Auipc { .. } => "auipc",
            Self::Jal { .. } => "jal",
            Self::Jalr { .. } => "jalr",
            Self::Branch { cond, .. } => cond.mnemonic(),
            Self::Load { op, .. } => op.mnemonic(),
            Self::Store { op, .. } => op.mnemonic(),
            Self::Fence {
                mode: FenceMode::Normal,
                ..
            } => "fence",
            Self::Fence {
                mode: FenceMode::Tso,
                ..
            } => "fence.tso",
            Self::Ecall => "ecall",
            Self::Ebreak => "ebreak",
        }
    }
}

/// Number of low U-immediate bits that are always zero.
const U_IMM_SHIFT: u32 = 12;

impl fmt::Display for Instruction {
    /// Formats the instruction in assembler syntax with numeric register
    /// names, e.g. `addi x1, x2, -5` or `ld x10, 8(x2)`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mnemonic = self.mnemonic();
        match *self {
            Self::Op { rd, rs1, rs2, .. } | Self::OpWord { rd, rs1, rs2, .. } => {
                write!(f, "{mnemonic} {rd}, {rs1}, {rs2}")
            }
            Self::OpImm { rd, rs1, imm, .. } | Self::AddImmWord { rd, rs1, imm } => {
                write!(f, "{mnemonic} {rd}, {rs1}, {imm}")
            }
            Self::ShiftImm { rd, rs1, shamt, .. } | Self::ShiftImmWord { rd, rs1, shamt, .. } => {
                write!(f, "{mnemonic} {rd}, {rs1}, {shamt}")
            }
            Self::Lui { rd, imm } | Self::Auipc { rd, imm } => {
                write!(f, "{mnemonic} {rd}, {:#x}", (imm as u32) >> U_IMM_SHIFT)
            }
            Self::Jal { rd, offset } => write!(f, "{mnemonic} {rd}, {offset}"),
            Self::Jalr { rd, rs1, offset }
            | Self::Load {
                rd, rs1, offset, ..
            } => write!(f, "{mnemonic} {rd}, {offset}({rs1})"),
            Self::Branch {
                rs1, rs2, offset, ..
            } => write!(f, "{mnemonic} {rs1}, {rs2}, {offset}"),
            Self::Store {
                rs1, rs2, offset, ..
            } => write!(f, "{mnemonic} {rs2}, {offset}({rs1})"),
            Self::Fence {
                mode: FenceMode::Normal,
                pred,
                succ,
            } => write!(f, "{mnemonic} {pred}, {succ}"),
            Self::Fence {
                mode: FenceMode::Tso,
                ..
            }
            | Self::Ecall
            | Self::Ebreak => f.write_str(mnemonic),
        }
    }
}

/// A successfully decoded 32-bit instruction: the raw word, its major
/// opcode, its format-level fields and its semantic [`Instruction`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DecodedInstruction {
    raw: u32,
    opcode: Opcode,
    fields: Fields,
    instruction: Instruction,
}

impl DecodedInstruction {
    pub(crate) const fn new(
        raw: u32,
        opcode: Opcode,
        fields: Fields,
        instruction: Instruction,
    ) -> Self {
        Self {
            raw,
            opcode,
            fields,
            instruction,
        }
    }

    /// The encoded instruction word.
    pub const fn raw(&self) -> u32 {
        self.raw
    }

    /// The major opcode.
    pub const fn opcode(&self) -> Opcode {
        self.opcode
    }

    /// The instruction format.
    pub const fn format(&self) -> Format {
        self.fields.format()
    }

    /// The format-level fields.
    pub const fn fields(&self) -> &Fields {
        &self.fields
    }

    /// The semantic instruction.
    pub const fn instruction(&self) -> &Instruction {
        &self.instruction
    }

    /// The encoded length. Every instruction this decoder accepts is 32 bits.
    pub const fn length(&self) -> InstructionLength {
        InstructionLength::Standard32
    }

    /// The encoded length in bytes.
    pub const fn length_bytes(&self) -> u64 {
        INSTRUCTION_BYTES
    }

    /// `rd`, if the format has one.
    pub const fn rd(&self) -> Option<Register> {
        self.fields.rd()
    }

    /// `rs1`, if the format has one.
    pub const fn rs1(&self) -> Option<Register> {
        self.fields.rs1()
    }

    /// `rs2`, if the format has one.
    pub const fn rs2(&self) -> Option<Register> {
        self.fields.rs2()
    }

    /// `funct3`, if the format has one.
    pub const fn funct3(&self) -> Option<u8> {
        self.fields.funct3()
    }

    /// `funct7`, if the format has one (R-type only).
    pub const fn funct7(&self) -> Option<u8> {
        self.fields.funct7()
    }

    /// The sign-extended format immediate, if the format has one.
    pub const fn imm(&self) -> Option<i32> {
        self.fields.imm()
    }
}

impl fmt::Display for DecodedInstruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.instruction.fmt(f)
    }
}
