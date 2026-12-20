//! Byte-addressable, little-endian physical memory.
//!
//! The memory is a single contiguous region of RAM starting at a
//! configurable base address. Every access is bounds-checked and either
//! completes entirely or fails without modifying anything.
//!
//! There is no address translation, no device mapping and no access
//! permissions here: those arrive with later milestones (Sv39, devices),
//! which will sit in front of this type rather than inside it.

mod error;
mod ram;

pub use error::MemoryError;
pub use ram::Memory;

/// Width of a single memory access.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AccessWidth {
    /// 8 bits.
    Byte,
    /// 16 bits.
    Half,
    /// 32 bits.
    Word,
    /// 64 bits.
    Double,
}

impl AccessWidth {
    /// Width in bytes.
    pub const fn bytes(self) -> usize {
        match self {
            Self::Byte => 1,
            Self::Half => 2,
            Self::Word => 4,
            Self::Double => 8,
        }
    }

    /// Width in bits.
    pub const fn bits(self) -> u32 {
        // Lossless: the largest width is 8 bytes.
        (self.bytes() as u32) * u8::BITS
    }
}
