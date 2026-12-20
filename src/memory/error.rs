//! Memory error model.

use std::error::Error;
use std::fmt;

/// A failed memory operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryError {
    /// Some byte of the access lies outside the memory region (including
    /// accesses whose end would wrap past the top of the address space).
    OutOfBounds {
        /// First byte address of the access.
        address: u64,
        /// Size of the access in bytes.
        size: usize,
    },
    /// The requested region is empty or extends past the top of the 64-bit
    /// address space.
    InvalidRegion {
        /// Requested base address.
        base: u64,
        /// Requested size in bytes.
        size: usize,
    },
    /// The host could not allocate backing storage for the region.
    AllocationFailed {
        /// Requested size in bytes.
        size: usize,
    },
}

impl fmt::Display for MemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfBounds { address, size } => {
                write!(f, "{size}-byte access at {address:#x} is out of bounds")
            }
            Self::InvalidRegion { base, size } => {
                write!(f, "invalid memory region of {size} bytes at {base:#x}")
            }
            Self::AllocationFailed { size } => {
                write!(f, "failed to allocate {size} bytes of memory")
            }
        }
    }
}

impl Error for MemoryError {}
