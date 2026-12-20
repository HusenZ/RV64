//! Decoder error model.
//!
//! A word that does not decode is either **illegal** (reserved or
//! malformed in every standard extension we know about) or **unsupported**
//! (a valid encoding of an extension this emulator does not implement yet).
//! Keeping the two apart lets later milestones grow the supported set
//! without changing how genuinely illegal words are reported.

use std::error::Error;
use std::fmt;

use super::opcode::InstructionLength;

/// Why a 32-bit word could not be decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DecodeError {
    raw: u32,
    kind: DecodeErrorKind,
}

impl DecodeError {
    pub(crate) const fn new(raw: u32, kind: DecodeErrorKind) -> Self {
        Self { raw, kind }
    }

    /// The word that failed to decode.
    pub const fn raw(&self) -> u32 {
        self.raw
    }

    /// The classification of the failure.
    pub const fn kind(&self) -> DecodeErrorKind {
        self.kind
    }
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cannot decode {:#010x}: {}", self.raw, self.kind)
    }
}

impl Error for DecodeError {}

/// Classification of a decode failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DecodeErrorKind {
    /// The encoding is reserved or malformed.
    Illegal(IllegalEncoding),
    /// The encoding belongs to an extension this emulator does not implement.
    Unsupported(Extension),
}

impl fmt::Display for DecodeErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Illegal(reason) => write!(f, "illegal instruction ({reason})"),
            Self::Unsupported(extension) => {
                write!(f, "unsupported instruction ({extension})")
            }
        }
    }
}

/// The specific way an encoding is illegal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IllegalEncoding {
    /// The low 16 bits are all zero. The specification defines this parcel
    /// as illegal so that zeroed memory never executes.
    ZeroInstruction,
    /// The length encoding selects a 48-bit or longer instruction; no such
    /// instructions are defined.
    ReservedLength(InstructionLength),
    /// The major opcode is reserved in the base opcode map.
    ReservedOpcode,
    /// `funct3` is not assigned for this major opcode.
    ReservedFunct3,
    /// `funct3` is assigned but not with this `funct7`.
    ReservedFunct7,
    /// The upper immediate bits of a shift-by-immediate are not a valid
    /// shift encoding, or the shift amount is out of range (`shamt[5]` set
    /// in a 32-bit shift).
    ReservedShiftEncoding,
    /// A `SYSTEM` encoding with `funct3 == 0` that is neither `ECALL` nor
    /// `EBREAK` nor a known privileged instruction.
    ReservedSystemEncoding,
}

impl fmt::Display for IllegalEncoding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroInstruction => f.write_str("all-zero instruction"),
            Self::ReservedLength(length) => write!(f, "reserved length encoding {length:?}"),
            Self::ReservedOpcode => f.write_str("reserved major opcode"),
            Self::ReservedFunct3 => f.write_str("reserved funct3"),
            Self::ReservedFunct7 => f.write_str("reserved funct7"),
            Self::ReservedShiftEncoding => f.write_str("reserved shift-immediate encoding"),
            Self::ReservedSystemEncoding => f.write_str("reserved SYSTEM encoding"),
        }
    }
}

/// Extensions whose encodings are recognised but not implemented.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Extension {
    /// C: 16-bit compressed instructions.
    Compressed,
    /// M: integer multiply and divide.
    MultiplyDivide,
    /// A: atomic memory operations.
    Atomic,
    /// F/D/Q: floating point (including vector loads and stores, which
    /// share the floating-point load/store opcodes).
    FloatingPoint,
    /// V: vector arithmetic.
    Vector,
    /// Zicsr: CSR access instructions.
    Zicsr,
    /// Zifencei: `FENCE.I`.
    Zifencei,
    /// Privileged architecture: `MRET`, `SRET`, `WFI`, `SFENCE.VMA`.
    Privileged,
    /// The opcode map's custom opcodes.
    Custom,
}

impl fmt::Display for Extension {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Compressed => "C extension",
            Self::MultiplyDivide => "M extension",
            Self::Atomic => "A extension",
            Self::FloatingPoint => "floating-point extension",
            Self::Vector => "V extension",
            Self::Zicsr => "Zicsr extension",
            Self::Zifencei => "Zifencei extension",
            Self::Privileged => "privileged architecture",
            Self::Custom => "custom extension",
        })
    }
}
