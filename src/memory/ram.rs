//! The flat RAM region.

use std::fmt;
use std::ops::Range;

use super::{AccessWidth, MemoryError};

/// A contiguous, zero-initialised RAM region at a fixed base address.
///
/// Multi-byte values are stored little-endian, as RISC-V requires.
///
/// Accesses need not be naturally aligned. The specification lets an
/// execution environment either perform misaligned loads and stores or
/// raise an exception; this emulator performs them, byte by byte, which is
/// deterministic and does not need a trap mechanism yet. An access that
/// straddles the end of the region fails as a whole and writes nothing.
#[derive(Clone, PartialEq, Eq)]
pub struct Memory {
    base: u64,
    bytes: Vec<u8>,
}

impl Memory {
    /// Creates a zero-filled region of `size` bytes starting at `base`.
    ///
    /// # Errors
    ///
    /// [`MemoryError::InvalidRegion`] if `size` is zero or the region would
    /// extend past `u64::MAX`; [`MemoryError::AllocationFailed`] if the host
    /// cannot provide the storage.
    pub fn new(base: u64, size: usize) -> Result<Self, MemoryError> {
        let invalid = MemoryError::InvalidRegion { base, size };
        let last_offset = u64::try_from(size)
            .ok()
            .and_then(|size| size.checked_sub(1))
            .ok_or(invalid)?;
        base.checked_add(last_offset).ok_or(invalid)?;

        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(size)
            .map_err(|_| MemoryError::AllocationFailed { size })?;
        bytes.resize(size, 0);
        Ok(Self { base, bytes })
    }

    /// Address of the first byte.
    pub const fn base(&self) -> u64 {
        self.base
    }

    /// Size in bytes.
    pub const fn size(&self) -> usize {
        self.bytes.len()
    }

    /// Whether every byte of `address..address + len` lies in the region.
    pub fn contains(&self, address: u64, len: usize) -> bool {
        self.range(address, len).is_ok()
    }

    /// Reads one byte.
    ///
    /// # Errors
    ///
    /// [`MemoryError::OutOfBounds`] if the byte is outside the region.
    pub fn read_u8(&self, address: u64) -> Result<u8, MemoryError> {
        self.read_array(address).map(u8::from_le_bytes)
    }

    /// Reads a little-endian 16-bit value.
    ///
    /// # Errors
    ///
    /// [`MemoryError::OutOfBounds`] if any byte is outside the region.
    pub fn read_u16(&self, address: u64) -> Result<u16, MemoryError> {
        self.read_array(address).map(u16::from_le_bytes)
    }

    /// Reads a little-endian 32-bit value.
    ///
    /// # Errors
    ///
    /// [`MemoryError::OutOfBounds`] if any byte is outside the region.
    pub fn read_u32(&self, address: u64) -> Result<u32, MemoryError> {
        self.read_array(address).map(u32::from_le_bytes)
    }

    /// Reads a little-endian 64-bit value.
    ///
    /// # Errors
    ///
    /// [`MemoryError::OutOfBounds`] if any byte is outside the region.
    pub fn read_u64(&self, address: u64) -> Result<u64, MemoryError> {
        self.read_array(address).map(u64::from_le_bytes)
    }

    /// Writes one byte.
    ///
    /// # Errors
    ///
    /// [`MemoryError::OutOfBounds`] if the byte is outside the region.
    pub fn write_u8(&mut self, address: u64, value: u8) -> Result<(), MemoryError> {
        self.write_bytes(address, &value.to_le_bytes())
    }

    /// Writes a 16-bit value little-endian.
    ///
    /// # Errors
    ///
    /// [`MemoryError::OutOfBounds`] if any byte is outside the region; then
    /// nothing is written.
    pub fn write_u16(&mut self, address: u64, value: u16) -> Result<(), MemoryError> {
        self.write_bytes(address, &value.to_le_bytes())
    }

    /// Writes a 32-bit value little-endian.
    ///
    /// # Errors
    ///
    /// [`MemoryError::OutOfBounds`] if any byte is outside the region; then
    /// nothing is written.
    pub fn write_u32(&mut self, address: u64, value: u32) -> Result<(), MemoryError> {
        self.write_bytes(address, &value.to_le_bytes())
    }

    /// Writes a 64-bit value little-endian.
    ///
    /// # Errors
    ///
    /// [`MemoryError::OutOfBounds`] if any byte is outside the region; then
    /// nothing is written.
    pub fn write_u64(&mut self, address: u64, value: u64) -> Result<(), MemoryError> {
        self.write_bytes(address, &value.to_le_bytes())
    }

    /// Reads a value of the given width, zero-extended to 64 bits.
    ///
    /// # Errors
    ///
    /// [`MemoryError::OutOfBounds`] if any byte is outside the region.
    pub fn read(&self, address: u64, width: AccessWidth) -> Result<u64, MemoryError> {
        match width {
            AccessWidth::Byte => self.read_u8(address).map(u64::from),
            AccessWidth::Half => self.read_u16(address).map(u64::from),
            AccessWidth::Word => self.read_u32(address).map(u64::from),
            AccessWidth::Double => self.read_u64(address),
        }
    }

    /// Writes the low `width` bits of `value`.
    ///
    /// # Errors
    ///
    /// [`MemoryError::OutOfBounds`] if any byte is outside the region; then
    /// nothing is written.
    pub fn write(
        &mut self,
        address: u64,
        width: AccessWidth,
        value: u64,
    ) -> Result<(), MemoryError> {
        let bytes = value.to_le_bytes();
        self.write_bytes(address, &bytes[..width.bytes()])
    }

    /// Borrows `len` bytes starting at `address`.
    ///
    /// # Errors
    ///
    /// [`MemoryError::OutOfBounds`] if any byte is outside the region.
    pub fn read_bytes(&self, address: u64, len: usize) -> Result<&[u8], MemoryError> {
        let range = self.range(address, len)?;
        Ok(&self.bytes[range])
    }

    /// Copies `data` into memory starting at `address`.
    ///
    /// # Errors
    ///
    /// [`MemoryError::OutOfBounds`] if any byte is outside the region; then
    /// nothing is written.
    pub fn write_bytes(&mut self, address: u64, data: &[u8]) -> Result<(), MemoryError> {
        let range = self.range(address, data.len())?;
        self.bytes[range].copy_from_slice(data);
        Ok(())
    }

    fn read_array<const N: usize>(&self, address: u64) -> Result<[u8; N], MemoryError> {
        let mut value = [0; N];
        value.copy_from_slice(self.read_bytes(address, N)?);
        Ok(value)
    }

    /// Translates an access into an index range of the backing storage,
    /// with overflow-checked arithmetic throughout.
    fn range(&self, address: u64, len: usize) -> Result<Range<usize>, MemoryError> {
        let fault = MemoryError::OutOfBounds { address, size: len };
        let start = address
            .checked_sub(self.base)
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or(fault)?;
        let end = start.checked_add(len).ok_or(fault)?;
        if end > self.bytes.len() {
            return Err(fault);
        }
        Ok(start..end)
    }
}

impl fmt::Debug for Memory {
    /// Shows the region, not its contents, which can be megabytes long.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Memory")
            .field("base", &format_args!("{:#x}", self.base))
            .field("size", &self.bytes.len())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0x8000_0000;
    const SIZE: usize = 64;

    fn memory() -> Memory {
        Memory::new(BASE, SIZE).unwrap()
    }

    #[test]
    fn new_memory_is_zeroed() {
        let mem = memory();
        assert_eq!(mem.base(), BASE);
        assert_eq!(mem.size(), SIZE);
        assert!(mem.read_bytes(BASE, SIZE).unwrap().iter().all(|&b| b == 0));
    }

    #[test]
    fn invalid_regions_are_rejected() {
        assert_eq!(
            Memory::new(BASE, 0),
            Err(MemoryError::InvalidRegion {
                base: BASE,
                size: 0
            })
        );
        assert_eq!(
            Memory::new(u64::MAX, 2),
            Err(MemoryError::InvalidRegion {
                base: u64::MAX,
                size: 2
            })
        );
        // The very last byte of the address space is a valid region.
        assert!(Memory::new(u64::MAX, 1).is_ok());
    }

    #[test]
    fn values_are_stored_little_endian() {
        let mut mem = memory();
        mem.write_u64(BASE, 0x0102_0304_0506_0708).unwrap();
        assert_eq!(
            mem.read_bytes(BASE, 8).unwrap(),
            &[0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01]
        );
        assert_eq!(mem.read_u32(BASE).unwrap(), 0x0506_0708);
        assert_eq!(mem.read_u16(BASE + 2).unwrap(), 0x0506);
        assert_eq!(mem.read_u8(BASE + 7).unwrap(), 0x01);
    }

    #[test]
    fn every_width_round_trips() {
        let mut mem = memory();
        mem.write_u8(BASE, 0xAB).unwrap();
        mem.write_u16(BASE + 8, 0xBEEF).unwrap();
        mem.write_u32(BASE + 16, 0xDEAD_BEEF).unwrap();
        mem.write_u64(BASE + 24, 0xFEED_FACE_CAFE_BABE).unwrap();
        assert_eq!(mem.read_u8(BASE).unwrap(), 0xAB);
        assert_eq!(mem.read_u16(BASE + 8).unwrap(), 0xBEEF);
        assert_eq!(mem.read_u32(BASE + 16).unwrap(), 0xDEAD_BEEF);
        assert_eq!(mem.read_u64(BASE + 24).unwrap(), 0xFEED_FACE_CAFE_BABE);
    }

    #[test]
    fn width_generic_accessors_truncate_and_zero_extend() {
        let mut mem = memory();
        mem.write(BASE, AccessWidth::Half, 0x1234_5678_9ABC_DEF0)
            .unwrap();
        assert_eq!(mem.read(BASE, AccessWidth::Double).unwrap(), 0xDEF0);
        mem.write(BASE, AccessWidth::Word, u64::MAX).unwrap();
        assert_eq!(mem.read(BASE, AccessWidth::Word).unwrap(), 0xFFFF_FFFF);
        assert_eq!(mem.read(BASE, AccessWidth::Byte).unwrap(), 0xFF);
    }

    #[test]
    fn misaligned_accesses_are_supported() {
        let mut mem = memory();
        mem.write_u64(BASE + 3, 0x1122_3344_5566_7788).unwrap();
        assert_eq!(mem.read_u64(BASE + 3).unwrap(), 0x1122_3344_5566_7788);
        assert_eq!(mem.read_u16(BASE + 4).unwrap(), 0x6677);
    }

    #[test]
    fn accesses_at_the_edges_of_the_region() {
        let mut mem = memory();
        let last = BASE + SIZE as u64 - 1;
        mem.write_u8(last, 0x5A).unwrap();
        assert_eq!(mem.read_u8(last).unwrap(), 0x5A);
        mem.write_u64(last - 7, 1).unwrap();

        assert_eq!(
            mem.read_u8(BASE - 1),
            Err(MemoryError::OutOfBounds {
                address: BASE - 1,
                size: 1
            })
        );
        assert_eq!(
            mem.read_u8(last + 1),
            Err(MemoryError::OutOfBounds {
                address: last + 1,
                size: 1
            })
        );
        assert_eq!(
            mem.read_u16(last),
            Err(MemoryError::OutOfBounds {
                address: last,
                size: 2
            })
        );
    }

    #[test]
    fn failed_writes_leave_memory_unchanged() {
        let mut mem = memory();
        let last = BASE + SIZE as u64 - 1;
        mem.write_u8(last - 1, 0x11).unwrap();
        mem.write_u8(last, 0x22).unwrap();
        // Straddles the end: two bytes would fit, the other six would not.
        assert!(mem.write_u64(last - 1, u64::MAX).is_err());
        assert_eq!(mem.read_u8(last - 1).unwrap(), 0x11);
        assert_eq!(mem.read_u8(last).unwrap(), 0x22);
    }

    #[test]
    fn address_arithmetic_never_wraps() {
        let mem = Memory::new(u64::MAX - 3, 4).unwrap();
        assert_eq!(mem.read_u32(u64::MAX - 3).unwrap(), 0);
        assert_eq!(
            mem.read_u64(u64::MAX - 3),
            Err(MemoryError::OutOfBounds {
                address: u64::MAX - 3,
                size: 8
            })
        );
        assert!(mem.read_u8(0).is_err());
        assert!(!mem.contains(u64::MAX, 2));
        assert!(mem.contains(u64::MAX, 1));
    }

    #[test]
    fn debug_output_does_not_dump_contents() {
        let rendered = format!("{:?}", memory());
        assert!(rendered.contains("0x80000000"));
        assert!(rendered.contains("size: 64"));
    }
}
