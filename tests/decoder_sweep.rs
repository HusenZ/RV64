//! Exhaustive and randomised decoder checks.
//!
//! The oracle is the RV64I instruction list in MASK/MATCH form, the format
//! used by the riscv-opcodes tables and by assemblers: a word is
//! instruction N iff `word & MASK_N == MATCH_N`. It is written independently
//! of the decoder's field-by-field logic, so agreement between the two is
//! meaningful evidence that the decoder accepts exactly the legal set.

mod common;

use rv64emu::decoder::{DecodeErrorKind, Instruction, decode};

/// Mask of `funct7 | funct3 | opcode` (R-type, and 32-bit shifts).
const MASK_R: u32 = 0xFE00_707F;
/// Mask of `funct3 | opcode` (I, S and B types).
const MASK_F3: u32 = 0x0000_707F;
/// Mask of `funct6 | funct3 | opcode` (64-bit shifts by immediate).
const MASK_SHIFT64: u32 = 0xFC00_707F;
/// Mask of `opcode` only (U and J types).
const MASK_OPCODE: u32 = 0x0000_007F;
/// Every bit (exact encodings).
const MASK_ALL: u32 = 0xFFFF_FFFF;

/// All 52 RV64I instructions (FENCE.TSO is a variant of FENCE).
const RV64I: &[(&str, u32, u32)] = &[
    ("lui", MASK_OPCODE, 0x0000_0037),
    ("auipc", MASK_OPCODE, 0x0000_0017),
    ("jal", MASK_OPCODE, 0x0000_006F),
    ("jalr", MASK_F3, 0x0000_0067),
    ("beq", MASK_F3, 0x0000_0063),
    ("bne", MASK_F3, 0x0000_1063),
    ("blt", MASK_F3, 0x0000_4063),
    ("bge", MASK_F3, 0x0000_5063),
    ("bltu", MASK_F3, 0x0000_6063),
    ("bgeu", MASK_F3, 0x0000_7063),
    ("lb", MASK_F3, 0x0000_0003),
    ("lh", MASK_F3, 0x0000_1003),
    ("lw", MASK_F3, 0x0000_2003),
    ("ld", MASK_F3, 0x0000_3003),
    ("lbu", MASK_F3, 0x0000_4003),
    ("lhu", MASK_F3, 0x0000_5003),
    ("lwu", MASK_F3, 0x0000_6003),
    ("sb", MASK_F3, 0x0000_0023),
    ("sh", MASK_F3, 0x0000_1023),
    ("sw", MASK_F3, 0x0000_2023),
    ("sd", MASK_F3, 0x0000_3023),
    ("addi", MASK_F3, 0x0000_0013),
    ("slti", MASK_F3, 0x0000_2013),
    ("sltiu", MASK_F3, 0x0000_3013),
    ("xori", MASK_F3, 0x0000_4013),
    ("ori", MASK_F3, 0x0000_6013),
    ("andi", MASK_F3, 0x0000_7013),
    ("slli", MASK_SHIFT64, 0x0000_1013),
    ("srli", MASK_SHIFT64, 0x0000_5013),
    ("srai", MASK_SHIFT64, 0x4000_5013),
    ("add", MASK_R, 0x0000_0033),
    ("sub", MASK_R, 0x4000_0033),
    ("sll", MASK_R, 0x0000_1033),
    ("slt", MASK_R, 0x0000_2033),
    ("sltu", MASK_R, 0x0000_3033),
    ("xor", MASK_R, 0x0000_4033),
    ("srl", MASK_R, 0x0000_5033),
    ("sra", MASK_R, 0x4000_5033),
    ("or", MASK_R, 0x0000_6033),
    ("and", MASK_R, 0x0000_7033),
    ("addiw", MASK_F3, 0x0000_001B),
    ("slliw", MASK_R, 0x0000_101B),
    ("srliw", MASK_R, 0x0000_501B),
    ("sraiw", MASK_R, 0x4000_501B),
    ("addw", MASK_R, 0x0000_003B),
    ("subw", MASK_R, 0x4000_003B),
    ("sllw", MASK_R, 0x0000_103B),
    ("srlw", MASK_R, 0x0000_503B),
    ("sraw", MASK_R, 0x4000_503B),
    ("fence", MASK_F3, 0x0000_000F),
    ("ecall", MASK_ALL, 0x0000_0073),
    ("ebreak", MASK_ALL, 0x0010_0073),
];

/// The oracle: the name of the RV64I instruction `raw` encodes, if any.
fn oracle(raw: u32) -> Option<&'static str> {
    let mut matches = RV64I
        .iter()
        .filter(|(_, mask, pattern)| raw & mask == *pattern)
        .map(|(name, _, _)| *name);
    let first = matches.next();
    assert_eq!(
        matches.next(),
        None,
        "oracle table is ambiguous for {raw:#010x}"
    );
    first
}

/// The oracle's name for a decoded instruction (FENCE.TSO is a FENCE).
fn base_name(instruction: &Instruction) -> &'static str {
    match instruction {
        Instruction::Fence { .. } => "fence",
        other => other.mnemonic(),
    }
}

/// Checks one word against the oracle and the round-trip encoder.
fn check(raw: u32) {
    match (decode(raw), oracle(raw)) {
        (Ok(decoded), Some(name)) => {
            let instruction = decoded.instruction();
            assert_eq!(
                base_name(instruction),
                name,
                "{raw:#010x} decoded as the wrong instruction"
            );
            if matches!(instruction, Instruction::Fence { .. }) {
                // rd, rs1 and reserved fm bits are architecturally ignored.
                assert_eq!(common::encode(instruction) & 0x0FF0_707F, raw & 0x0FF0_707F);
            } else {
                assert_eq!(
                    common::encode(instruction),
                    raw,
                    "{raw:#010x} ({decoded}) does not re-encode to itself"
                );
            }
        }
        (Err(error), None) => assert_eq!(error.raw(), raw),
        (Ok(decoded), None) => panic!("{raw:#010x} is not RV64I but decoded as {decoded}"),
        (Err(error), Some(name)) => panic!("{raw:#010x} is `{name}` but failed: {error}"),
    }
}

/// Every opcode × funct3 × inst[31:25] combination, with several register
/// field patterns (including the ones ECALL/EBREAK/privileged checks
/// depend on). 128 × 8 × 128 × 7 ≈ 917k words.
#[test]
fn exhaustive_opcode_funct_sweep_matches_oracle() {
    // (rd, rs1, rs2) field values.
    let register_patterns = [
        (0, 0, 0),
        (0, 0, 1),
        (0, 0, 2),
        (1, 0, 0),
        (0, 1, 0),
        (31, 31, 31),
        (10, 21, 5),
    ];
    for opcode in 0..128u32 {
        for funct3 in 0..8u32 {
            for upper in 0..128u32 {
                for &(rd, rs1, rs2) in &register_patterns {
                    let raw = (upper << 25)
                        | (rs2 << 20)
                        | (rs1 << 15)
                        | (funct3 << 12)
                        | (rd << 7)
                        | opcode;
                    check(raw);
                }
            }
        }
    }
}

/// Deterministic pseudo-random words (xorshift64*, fixed seed).
struct Words(u64);

impl Iterator for Words {
    type Item = u32;
    fn next(&mut self) -> Option<u32> {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        Some((self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32)
    }
}

#[test]
fn random_words_match_oracle_and_round_trip() {
    let mut legal = 0;
    for raw in Words(0x5EED_1234_ABCD_0001).take(2_000_000) {
        check(raw);
        legal += usize::from(oracle(raw).is_some());
    }
    // Sanity: the sample actually exercised the legal space.
    // About 5% of random words are legal RV64I.
    assert!(legal > 50_000, "only {legal} legal words sampled");
}

/// Random words forced into each supported major opcode, so every family
/// is exercised with random operands and immediates.
#[test]
fn random_operands_in_every_rv64i_opcode() {
    let opcodes = [
        0x03, 0x0F, 0x13, 0x17, 0x1B, 0x23, 0x33, 0x37, 0x3B, 0x63, 0x67, 0x6F, 0x73,
    ];
    for (index, raw) in Words(0xC0FF_EE00_0000_0042).take(1_300_000).enumerate() {
        check((raw & !0x7F) | opcodes[index % opcodes.len()]);
    }
}

#[test]
fn every_illegal_word_has_a_classification() {
    // Every non-RV64I word maps to exactly one of the two error kinds and
    // reports the raw word; this is checked implicitly by `check`, here we
    // make sure both kinds actually occur in a random sample.
    let (mut illegal, mut unsupported) = (0, 0);
    for raw in Words(0xBAD_C0DE).take(200_000) {
        if let Err(error) = decode(raw) {
            match error.kind() {
                DecodeErrorKind::Illegal(_) => illegal += 1,
                DecodeErrorKind::Unsupported(_) => unsupported += 1,
            }
        }
    }
    assert!(illegal > 0 && unsupported > 0);
}
