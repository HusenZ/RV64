//! Integer register specifiers and the integer register file.

use std::fmt;

/// Number of integer registers defined by RV64I (`x0`–`x31`).
pub const REGISTER_COUNT: usize = 32;

/// A validated integer register specifier, `x0`–`x31`.
///
/// The wrapped index is always below [`REGISTER_COUNT`], so indexing the
/// register file with a `Register` can never go out of bounds. Decoded
/// instructions carry `Register`s rather than raw 5-bit fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Register(u8);

impl Register {
    /// `x0`, the hardwired zero register.
    pub const ZERO: Self = Self(0);

    /// Returns the register with the given index, or `None` if `index >= 32`.
    pub const fn new(index: u8) -> Option<Self> {
        if (index as usize) < REGISTER_COUNT {
            Some(Self(index))
        } else {
            None
        }
    }

    /// Builds a register from a 5-bit instruction field.
    ///
    /// Bits above the field width are discarded; the decoder only ever passes
    /// values it has already extracted as 5-bit fields.
    pub(crate) const fn from_field(field: u32) -> Self {
        // REGISTER_COUNT is a power of two, so `COUNT - 1` is the field mask.
        Self((field & (REGISTER_COUNT as u32 - 1)) as u8)
    }

    /// The register's index, `0..=31`.
    pub const fn index(self) -> u8 {
        self.0
    }

    /// Whether this is `x0`.
    pub const fn is_zero(self) -> bool {
        self.0 == 0
    }
}

impl fmt::Display for Register {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "x{}", self.0)
    }
}

/// The 32 general-purpose 64-bit integer registers.
///
/// `x0` is hardwired to zero: writes to it are discarded, so it always reads
/// as zero. This is enforced here, in one place, rather than by every
/// instruction implementation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegisterFile {
    values: [u64; REGISTER_COUNT],
}

impl RegisterFile {
    /// A register file with every register cleared to zero.
    pub const fn new() -> Self {
        Self {
            values: [0; REGISTER_COUNT],
        }
    }

    /// Reads a register. `x0` always reads as zero.
    pub const fn read(&self, register: Register) -> u64 {
        self.values[register.0 as usize]
    }

    /// Writes a register. Writes to `x0` are architecturally discarded.
    pub const fn write(&mut self, register: Register, value: u64) {
        if !register.is_zero() {
            self.values[register.0 as usize] = value;
        }
    }

    /// A copy of all 32 register values, indexed by register number.
    pub const fn snapshot(&self) -> [u64; REGISTER_COUNT] {
        self.values
    }
}

impl Default for RegisterFile {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn register_new_accepts_only_valid_indices() {
        for index in 0..32u8 {
            assert_eq!(Register::new(index).map(Register::index), Some(index));
        }
        assert_eq!(Register::new(32), None);
        assert_eq!(Register::new(u8::MAX), None);
    }

    #[test]
    fn from_field_discards_bits_above_the_field() {
        assert_eq!(Register::from_field(0b1_1111).index(), 31);
        assert_eq!(Register::from_field(0b10_0011).index(), 3);
    }

    #[test]
    fn every_register_except_x0_holds_its_value() {
        let mut file = RegisterFile::new();
        for index in 1..32u8 {
            let register = Register::new(index).unwrap();
            file.write(register, 0x0101_0101_0101_0101 * u64::from(index));
        }
        for index in 1..32u8 {
            let register = Register::new(index).unwrap();
            assert_eq!(
                file.read(register),
                0x0101_0101_0101_0101 * u64::from(index)
            );
        }
    }

    #[test]
    fn writes_to_x0_are_discarded() {
        let mut file = RegisterFile::new();
        file.write(Register::ZERO, u64::MAX);
        assert_eq!(file.read(Register::ZERO), 0);
        assert_eq!(file.snapshot(), [0; REGISTER_COUNT]);
    }

    #[test]
    fn display_uses_numeric_names() {
        assert_eq!(Register::new(31).unwrap().to_string(), "x31");
        assert_eq!(Register::ZERO.to_string(), "x0");
    }
}
