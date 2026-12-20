//! Major opcodes and the instruction-length encoding.

use super::error::{DecodeErrorKind, Extension, IllegalEncoding};
use super::formats::Format;

/// The major opcodes (`inst[6:0]`) used by RV64I.
///
/// Discriminants are the encodings from the specification's "RISC-V base
/// opcode map". Major opcodes that belong to other extensions are not
/// variants: they cannot appear in a successfully decoded instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Opcode {
    /// Loads (`LB` … `LWU`).
    Load = 0b000_0011,
    /// `FENCE` (and `FENCE.I`, which is unsupported).
    MiscMem = 0b000_1111,
    /// Register–immediate ALU operations.
    OpImm = 0b001_0011,
    /// `AUIPC`.
    Auipc = 0b001_0111,
    /// 32-bit register–immediate operations (`ADDIW`, `S*IW`).
    OpImm32 = 0b001_1011,
    /// Stores (`SB` … `SD`).
    Store = 0b010_0011,
    /// Register–register ALU operations.
    Op = 0b011_0011,
    /// `LUI`.
    Lui = 0b011_0111,
    /// 32-bit register–register operations (`ADDW` … `SRAW`).
    Op32 = 0b011_1011,
    /// Conditional branches.
    Branch = 0b110_0011,
    /// `JALR`.
    Jalr = 0b110_0111,
    /// `JAL`.
    Jal = 0b110_1111,
    /// `ECALL`, `EBREAK` (and CSR/privileged instructions, unsupported).
    System = 0b111_0011,
}

/// Major opcodes of the 32-bit opcode map that RV64I does not use.
mod foreign {
    pub const LOAD_FP: u8 = 0b000_0111;
    pub const CUSTOM_0: u8 = 0b000_1011;
    pub const STORE_FP: u8 = 0b010_0111;
    pub const CUSTOM_1: u8 = 0b010_1011;
    pub const AMO: u8 = 0b010_1111;
    pub const MADD: u8 = 0b100_0011;
    pub const MSUB: u8 = 0b100_0111;
    pub const NMSUB: u8 = 0b100_1011;
    pub const NMADD: u8 = 0b100_1111;
    pub const OP_FP: u8 = 0b101_0011;
    pub const OP_V: u8 = 0b101_0111;
    pub const CUSTOM_2: u8 = 0b101_1011;
    pub const CUSTOM_3: u8 = 0b111_1011;
}

impl Opcode {
    /// The 7-bit encoding of this opcode.
    pub const fn bits(self) -> u8 {
        self as u8
    }

    /// The instruction format every instruction with this opcode uses.
    pub const fn format(self) -> Format {
        match self {
            Self::Op | Self::Op32 => Format::R,
            Self::Load
            | Self::MiscMem
            | Self::OpImm
            | Self::OpImm32
            | Self::Jalr
            | Self::System => Format::I,
            Self::Store => Format::S,
            Self::Branch => Format::B,
            Self::Lui | Self::Auipc => Format::U,
            Self::Jal => Format::J,
        }
    }

    /// Classifies the major opcode of a 32-bit instruction.
    ///
    /// Opcodes of other standard extensions report which extension they
    /// belong to; the two opcodes the map leaves reserved are illegal.
    pub(crate) const fn classify(bits: u8) -> Result<Self, DecodeErrorKind> {
        use foreign::*;
        Ok(match bits {
            0b000_0011 => Self::Load,
            0b000_1111 => Self::MiscMem,
            0b001_0011 => Self::OpImm,
            0b001_0111 => Self::Auipc,
            0b001_1011 => Self::OpImm32,
            0b010_0011 => Self::Store,
            0b011_0011 => Self::Op,
            0b011_0111 => Self::Lui,
            0b011_1011 => Self::Op32,
            0b110_0011 => Self::Branch,
            0b110_0111 => Self::Jalr,
            0b110_1111 => Self::Jal,
            0b111_0011 => Self::System,
            LOAD_FP | STORE_FP | MADD | MSUB | NMSUB | NMADD | OP_FP => {
                return Err(DecodeErrorKind::Unsupported(Extension::FloatingPoint));
            }
            AMO => return Err(DecodeErrorKind::Unsupported(Extension::Atomic)),
            OP_V => return Err(DecodeErrorKind::Unsupported(Extension::Vector)),
            CUSTOM_0 | CUSTOM_1 | CUSTOM_2 | CUSTOM_3 => {
                return Err(DecodeErrorKind::Unsupported(Extension::Custom));
            }
            _ => return Err(DecodeErrorKind::Illegal(IllegalEncoding::ReservedOpcode)),
        })
    }
}

/// Instruction length as encoded by the low bits of the first 16-bit parcel
/// (specification section "Expanded Instruction-Length Encoding").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InstructionLength {
    /// 16-bit compressed instruction: `inst[1:0] != 0b11`.
    Compressed16,
    /// 32-bit instruction: `inst[1:0] == 0b11` and `inst[4:2] != 0b111`.
    Standard32,
    /// 48-bit instruction: `inst[5:0] == 0b01_1111`.
    Extended48,
    /// 64-bit instruction: `inst[6:0] == 0b011_1111`.
    Extended64,
    /// 80-bit or longer (or reserved): `inst[6:0] == 0b111_1111`.
    Extended80OrLonger,
}

/// `inst[1:0]` of every non-compressed instruction.
const NOT_COMPRESSED: u16 = 0b11;
/// `inst[4:0]` shared by all encodings longer than 32 bits.
const LONGER_THAN_32: u16 = 0b1_1111;
/// Bits `inst[5:0]`, which identify a 48-bit instruction.
const LENGTH_48_MASK: u16 = 0b11_1111;
/// `inst[5:0]` of a 48-bit instruction.
const LENGTH_48: u16 = 0b01_1111;
/// Bits `inst[6:0]`, which identify a 64-bit instruction.
const LENGTH_64_MASK: u16 = 0b111_1111;
/// `inst[6:0]` of a 64-bit instruction.
const LENGTH_64: u16 = 0b011_1111;

impl InstructionLength {
    /// Determines the instruction length from the first (lowest-addressed)
    /// 16-bit parcel.
    pub const fn from_first_parcel(parcel: u16) -> Self {
        if parcel & NOT_COMPRESSED != NOT_COMPRESSED {
            Self::Compressed16
        } else if parcel & LONGER_THAN_32 != LONGER_THAN_32 {
            Self::Standard32
        } else if parcel & LENGTH_48_MASK == LENGTH_48 {
            Self::Extended48
        } else if parcel & LENGTH_64_MASK == LENGTH_64 {
            Self::Extended64
        } else {
            Self::Extended80OrLonger
        }
    }

    /// The length in bytes, if it is fixed by the first parcel.
    pub const fn bytes(self) -> Option<u8> {
        match self {
            Self::Compressed16 => Some(2),
            Self::Standard32 => Some(4),
            Self::Extended48 => Some(6),
            Self::Extended64 => Some(8),
            Self::Extended80OrLonger => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn length_encoding_follows_the_spec_table() {
        assert_eq!(
            InstructionLength::from_first_parcel(0x0001),
            InstructionLength::Compressed16
        );
        assert_eq!(
            InstructionLength::from_first_parcel(0x0002),
            InstructionLength::Compressed16
        );
        assert_eq!(
            InstructionLength::from_first_parcel(0x0000),
            InstructionLength::Compressed16
        );
        assert_eq!(
            InstructionLength::from_first_parcel(0x0013),
            InstructionLength::Standard32
        );
        assert_eq!(
            InstructionLength::from_first_parcel(0x0073),
            InstructionLength::Standard32
        );
        assert_eq!(
            InstructionLength::from_first_parcel(0x001F),
            InstructionLength::Extended48
        );
        assert_eq!(
            InstructionLength::from_first_parcel(0x005F),
            InstructionLength::Extended48
        );
        assert_eq!(
            InstructionLength::from_first_parcel(0x003F),
            InstructionLength::Extended64
        );
        assert_eq!(
            InstructionLength::from_first_parcel(0x007F),
            InstructionLength::Extended80OrLonger
        );
        assert_eq!(
            InstructionLength::from_first_parcel(0xFFFF),
            InstructionLength::Extended80OrLonger
        );
    }

    #[test]
    fn format_of_every_opcode() {
        assert_eq!(Opcode::Op.format(), Format::R);
        assert_eq!(Opcode::Op32.format(), Format::R);
        assert_eq!(Opcode::Load.format(), Format::I);
        assert_eq!(Opcode::OpImm.format(), Format::I);
        assert_eq!(Opcode::OpImm32.format(), Format::I);
        assert_eq!(Opcode::Jalr.format(), Format::I);
        assert_eq!(Opcode::MiscMem.format(), Format::I);
        assert_eq!(Opcode::System.format(), Format::I);
        assert_eq!(Opcode::Store.format(), Format::S);
        assert_eq!(Opcode::Branch.format(), Format::B);
        assert_eq!(Opcode::Lui.format(), Format::U);
        assert_eq!(Opcode::Auipc.format(), Format::U);
        assert_eq!(Opcode::Jal.format(), Format::J);
    }

    #[test]
    fn classify_round_trips_supported_opcodes() {
        for opcode in [
            Opcode::Load,
            Opcode::MiscMem,
            Opcode::OpImm,
            Opcode::Auipc,
            Opcode::OpImm32,
            Opcode::Store,
            Opcode::Op,
            Opcode::Lui,
            Opcode::Op32,
            Opcode::Branch,
            Opcode::Jalr,
            Opcode::Jal,
            Opcode::System,
        ] {
            assert_eq!(Opcode::classify(opcode.bits()), Ok(opcode));
        }
    }
}
