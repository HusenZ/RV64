//! M1 decoder tests against hand-encoded fixtures.
//!
//! Each fixture word is the encoding a standard RISC-V assembler produces
//! for the instruction in the comment, worked out by hand from the
//! specification's format figures.

mod common;

use common::x;
use rv64emu::decoder::{
    AluImmOp, AluOp, BranchCondition, DecodeErrorKind, Extension, FenceMode, FenceSet, Format,
    IllegalEncoding, Instruction, InstructionLength, LoadOp, Opcode, ShiftOp, StoreOp, WordOp,
    decode,
};

fn decoded(raw: u32) -> Instruction {
    match decode(raw) {
        Ok(decoded) => *decoded.instruction(),
        Err(error) => panic!("{raw:#010x} should decode: {error}"),
    }
}

fn error_kind(raw: u32) -> DecodeErrorKind {
    match decode(raw) {
        Ok(decoded) => panic!("{raw:#010x} should not decode, got {decoded}"),
        Err(error) => {
            assert_eq!(error.raw(), raw);
            error.kind()
        }
    }
}

fn illegal(raw: u32) -> IllegalEncoding {
    match error_kind(raw) {
        DecodeErrorKind::Illegal(reason) => reason,
        other => panic!("{raw:#010x} should be illegal, got {other}"),
    }
}

fn unsupported(raw: u32) -> Extension {
    match error_kind(raw) {
        DecodeErrorKind::Unsupported(extension) => extension,
        other => panic!("{raw:#010x} should be unsupported, got {other}"),
    }
}

mod formats {
    use super::*;

    #[test]
    fn r_type_fields() {
        // sub x3, x1, x2
        let d = decode(0x4020_81B3).unwrap();
        assert_eq!(d.opcode(), Opcode::Op);
        assert_eq!(d.format(), Format::R);
        assert_eq!(d.rd(), Some(x(3)));
        assert_eq!(d.rs1(), Some(x(1)));
        assert_eq!(d.rs2(), Some(x(2)));
        assert_eq!(d.funct3(), Some(0b000));
        assert_eq!(d.funct7(), Some(0b010_0000));
        assert_eq!(d.imm(), None);
        assert_eq!(d.length(), InstructionLength::Standard32);
        assert_eq!(d.length_bytes(), 4);
        assert_eq!(d.raw(), 0x4020_81B3);
    }

    #[test]
    fn i_type_fields() {
        // ld a0, 8(sp)
        let d = decode(0x0081_3503).unwrap();
        assert_eq!(d.opcode(), Opcode::Load);
        assert_eq!(d.format(), Format::I);
        assert_eq!(d.rd(), Some(x(10)));
        assert_eq!(d.rs1(), Some(x(2)));
        assert_eq!(d.rs2(), None);
        assert_eq!(d.funct3(), Some(0b011));
        assert_eq!(d.funct7(), None);
        assert_eq!(d.imm(), Some(8));
    }

    #[test]
    fn s_type_fields() {
        // sw a0, -20(s0)
        let d = decode(0xFEA4_2623).unwrap();
        assert_eq!(d.opcode(), Opcode::Store);
        assert_eq!(d.format(), Format::S);
        assert_eq!(d.rd(), None);
        assert_eq!(d.rs1(), Some(x(8)));
        assert_eq!(d.rs2(), Some(x(10)));
        assert_eq!(d.funct3(), Some(0b010));
        assert_eq!(d.imm(), Some(-20));
    }

    #[test]
    fn b_type_fields() {
        // bne a0, a1, -4
        let d = decode(0xFEB5_1EE3).unwrap();
        assert_eq!(d.opcode(), Opcode::Branch);
        assert_eq!(d.format(), Format::B);
        assert_eq!(d.rd(), None);
        assert_eq!(d.rs1(), Some(x(10)));
        assert_eq!(d.rs2(), Some(x(11)));
        assert_eq!(d.funct3(), Some(0b001));
        assert_eq!(d.imm(), Some(-4));
    }

    #[test]
    fn u_type_fields() {
        // lui a0, 0x12345
        let d = decode(0x1234_5537).unwrap();
        assert_eq!(d.opcode(), Opcode::Lui);
        assert_eq!(d.format(), Format::U);
        assert_eq!(d.rd(), Some(x(10)));
        assert_eq!(d.rs1(), None);
        assert_eq!(d.funct3(), None);
        assert_eq!(d.imm(), Some(0x1234_5000));
    }

    #[test]
    fn j_type_fields() {
        // jal x0, -4
        let d = decode(0xFFDF_F06F).unwrap();
        assert_eq!(d.opcode(), Opcode::Jal);
        assert_eq!(d.format(), Format::J);
        assert_eq!(d.rd(), Some(x(0)));
        assert_eq!(d.rs1(), None);
        assert_eq!(d.imm(), Some(-4));
    }

    #[test]
    fn register_fields_cover_x31() {
        // add x31, x31, x31
        let d = decode(0x01FF_8FB3).unwrap();
        assert_eq!(
            *d.instruction(),
            Instruction::Op {
                op: AluOp::Add,
                rd: x(31),
                rs1: x(31),
                rs2: x(31)
            }
        );
    }
}

mod immediates {
    use super::*;

    #[test]
    fn i_immediate_extremes() {
        // addi x0, x0, 2047 / -2048 / -1
        assert_eq!(
            decoded(0x7FF0_0013),
            Instruction::OpImm {
                op: AluImmOp::Add,
                rd: x(0),
                rs1: x(0),
                imm: 2047
            }
        );
        assert_eq!(
            decoded(0x8000_0013),
            Instruction::OpImm {
                op: AluImmOp::Add,
                rd: x(0),
                rs1: x(0),
                imm: -2048
            }
        );
        // li a0, -1
        assert_eq!(
            decoded(0xFFF0_0513),
            Instruction::OpImm {
                op: AluImmOp::Add,
                rd: x(10),
                rs1: x(0),
                imm: -1
            }
        );
    }

    #[test]
    fn s_immediate_extremes() {
        // sb x0, 2047(x0) / sb x0, -2048(x0)
        assert_eq!(
            decoded(0x7E00_0FA3),
            Instruction::Store {
                op: StoreOp::Sb,
                rs1: x(0),
                rs2: x(0),
                offset: 2047
            }
        );
        assert_eq!(
            decoded(0x8000_0023),
            Instruction::Store {
                op: StoreOp::Sb,
                rs1: x(0),
                rs2: x(0),
                offset: -2048
            }
        );
    }

    #[test]
    fn branch_offset_reconstruction() {
        let beq = |offset| Instruction::Branch {
            cond: BranchCondition::Eq,
            rs1: x(0),
            rs2: x(0),
            offset,
        };
        assert_eq!(decoded(0x7E00_0FE3), beq(4094));
        assert_eq!(decoded(0x8000_0063), beq(-4096));
        assert_eq!(decoded(0xFE00_0EE3), beq(-4));
        assert_eq!(decoded(0x0000_0163), beq(2));
        // Each scrambled field in isolation: imm[11] (inst[7]),
        // imm[10:5] (inst[30:25]), imm[4:1] (inst[11:8]).
        assert_eq!(decoded(0x0000_00E3), beq(2048));
        assert_eq!(decoded(0x7E00_0063), beq(2016));
        assert_eq!(decoded(0x0000_0F63), beq(30));
    }

    #[test]
    fn jump_offset_reconstruction() {
        let jal = |offset| Instruction::Jal { rd: x(0), offset };
        assert_eq!(decoded(0x7FFF_F06F), jal(1_048_574));
        assert_eq!(decoded(0x8000_006F), jal(-1_048_576));
        assert_eq!(decoded(0xFFDF_F06F), jal(-4));
        assert_eq!(decoded(0xFFFF_F06F), jal(-2));
        // Each scrambled field in isolation: imm[19:12] (inst[19:12]),
        // imm[11] (inst[20]), imm[10:1] (inst[30:21]).
        assert_eq!(decoded(0x000F_F06F), jal(0xF_F000));
        assert_eq!(decoded(0x0010_006F), jal(2048));
        assert_eq!(decoded(0x7FE0_006F), jal(2046));
        // jal ra, 0
        assert_eq!(
            decoded(0x0000_00EF),
            Instruction::Jal {
                rd: x(1),
                offset: 0
            }
        );
    }

    #[test]
    fn upper_immediates_are_sign_bearing() {
        assert_eq!(
            decoded(0x8000_0037),
            Instruction::Lui {
                rd: x(0),
                imm: i32::MIN
            }
        );
        assert_eq!(
            decoded(0xFFFF_F0B7),
            Instruction::Lui {
                rd: x(1),
                imm: -4096
            }
        );
        // auipc ra, 0
        assert_eq!(
            decoded(0x0000_0097),
            Instruction::Auipc { rd: x(1), imm: 0 }
        );
        assert_eq!(
            decoded(0xFFFF_F097),
            Instruction::Auipc {
                rd: x(1),
                imm: -4096
            }
        );
    }
}

mod families {
    use super::*;

    #[test]
    fn register_register_operations() {
        let cases = [
            (0x00B5_0533, AluOp::Add),  // add a0, a0, a1
            (0x40B5_0533, AluOp::Sub),  // sub
            (0x00B5_1533, AluOp::Sll),  // sll
            (0x00B5_2533, AluOp::Slt),  // slt
            (0x00B5_3533, AluOp::Sltu), // sltu
            (0x00B5_4533, AluOp::Xor),  // xor
            (0x00B5_5533, AluOp::Srl),  // srl
            (0x40B5_5533, AluOp::Sra),  // sra
            (0x00B5_6533, AluOp::Or),   // or
            (0x00B5_7533, AluOp::And),  // and
        ];
        for (raw, op) in cases {
            assert_eq!(
                decoded(raw),
                Instruction::Op {
                    op,
                    rd: x(10),
                    rs1: x(10),
                    rs2: x(11)
                }
            );
        }
        // snez a0, a1 = sltu a0, x0, a1
        assert_eq!(
            decoded(0x00B0_3533),
            Instruction::Op {
                op: AluOp::Sltu,
                rd: x(10),
                rs1: x(0),
                rs2: x(11)
            }
        );
    }

    #[test]
    fn register_immediate_operations() {
        let cases = [
            (0x0015_0513, AluImmOp::Add, 1),   // addi a0, a0, 1
            (0x0015_2513, AluImmOp::Slt, 1),   // slti
            (0x0015_3513, AluImmOp::Sltu, 1),  // sltiu (seqz)
            (0xFFF5_4513, AluImmOp::Xor, -1),  // xori (not)
            (0x0FF5_6513, AluImmOp::Or, 255),  // ori
            (0x0FF5_7513, AluImmOp::And, 255), // andi
        ];
        for (raw, op, imm) in cases {
            assert_eq!(
                decoded(raw),
                Instruction::OpImm {
                    op,
                    rd: x(10),
                    rs1: x(10),
                    imm
                }
            );
        }
    }

    #[test]
    fn shift_immediates_use_six_bit_amounts() {
        let shift = |op, shamt| Instruction::ShiftImm {
            op,
            rd: x(10),
            rs1: x(10),
            shamt,
        };
        assert_eq!(decoded(0x0205_1513), shift(ShiftOp::Sll, 32)); // slli a0, a0, 32
        assert_eq!(decoded(0x0205_5513), shift(ShiftOp::Srl, 32)); // srli a0, a0, 32
        assert_eq!(decoded(0x43F5_5513), shift(ShiftOp::Sra, 63)); // srai a0, a0, 63
        assert_eq!(decoded(0x03F5_1513), shift(ShiftOp::Sll, 63)); // slli a0, a0, 63
        assert_eq!(decoded(0x0005_1513), shift(ShiftOp::Sll, 0)); //  slli a0, a0, 0
    }

    #[test]
    fn word_operations() {
        let op = |op| Instruction::OpWord {
            op,
            rd: x(10),
            rs1: x(10),
            rs2: x(11),
        };
        assert_eq!(decoded(0x00B5_053B), op(WordOp::Add)); // addw
        assert_eq!(decoded(0x40B5_053B), op(WordOp::Sub)); // subw
        assert_eq!(decoded(0x00B5_153B), op(WordOp::Sll)); // sllw
        assert_eq!(decoded(0x00B5_553B), op(WordOp::Srl)); // srlw
        assert_eq!(decoded(0x40B5_553B), op(WordOp::Sra)); // sraw

        // addiw a0, a0, -1 and sext.w a0, a0
        assert_eq!(
            decoded(0xFFF5_051B),
            Instruction::AddImmWord {
                rd: x(10),
                rs1: x(10),
                imm: -1
            }
        );
        assert_eq!(
            decoded(0x0005_051B),
            Instruction::AddImmWord {
                rd: x(10),
                rs1: x(10),
                imm: 0
            }
        );

        let shift = |op, shamt| Instruction::ShiftImmWord {
            op,
            rd: x(10),
            rs1: x(10),
            shamt,
        };
        assert_eq!(decoded(0x01F5_151B), shift(ShiftOp::Sll, 31)); // slliw a0, a0, 31
        assert_eq!(decoded(0x0015_551B), shift(ShiftOp::Srl, 1)); //  srliw a0, a0, 1
        assert_eq!(decoded(0x4015_551B), shift(ShiftOp::Sra, 1)); //  sraiw a0, a0, 1
    }

    #[test]
    fn loads() {
        let cases = [
            (0x0005_8503, LoadOp::Lb),  // lb a0, 0(a1)
            (0x0005_9503, LoadOp::Lh),  // lh
            (0x0005_A503, LoadOp::Lw),  // lw
            (0x0005_B503, LoadOp::Ld),  // ld
            (0x0005_C503, LoadOp::Lbu), // lbu
            (0x0005_D503, LoadOp::Lhu), // lhu
            (0x0005_E503, LoadOp::Lwu), // lwu
        ];
        for (raw, op) in cases {
            assert_eq!(
                decoded(raw),
                Instruction::Load {
                    op,
                    rd: x(10),
                    rs1: x(11),
                    offset: 0
                }
            );
        }
        // lw a0, -4(s0)
        assert_eq!(
            decoded(0xFFC4_2503),
            Instruction::Load {
                op: LoadOp::Lw,
                rd: x(10),
                rs1: x(8),
                offset: -4
            }
        );
    }

    #[test]
    fn stores() {
        let cases = [
            (0x00A5_8023, StoreOp::Sb), // sb a0, 0(a1)
            (0x00A5_9023, StoreOp::Sh), // sh
            (0x00A5_A023, StoreOp::Sw), // sw
            (0x00A5_B023, StoreOp::Sd), // sd
        ];
        for (raw, op) in cases {
            assert_eq!(
                decoded(raw),
                Instruction::Store {
                    op,
                    rs1: x(11),
                    rs2: x(10),
                    offset: 0
                }
            );
        }
        // sd ra, 8(sp)
        assert_eq!(
            decoded(0x0011_3423),
            Instruction::Store {
                op: StoreOp::Sd,
                rs1: x(2),
                rs2: x(1),
                offset: 8
            }
        );
    }

    #[test]
    fn conditional_branches() {
        let cases = [
            (0x00B5_0463, BranchCondition::Eq),  // beq a0, a1, 8
            (0x00B5_1463, BranchCondition::Ne),  // bne
            (0x00B5_4463, BranchCondition::Lt),  // blt
            (0x00B5_5463, BranchCondition::Ge),  // bge
            (0x00B5_6463, BranchCondition::Ltu), // bltu
            (0x00B5_7463, BranchCondition::Geu), // bgeu
        ];
        for (raw, cond) in cases {
            assert_eq!(
                decoded(raw),
                Instruction::Branch {
                    cond,
                    rs1: x(10),
                    rs2: x(11),
                    offset: 8
                }
            );
        }
    }

    #[test]
    fn jumps() {
        // ret = jalr x0, 0(ra)
        assert_eq!(
            decoded(0x0000_8067),
            Instruction::Jalr {
                rd: x(0),
                rs1: x(1),
                offset: 0
            }
        );
        // jalr ra, -16(t0)
        assert_eq!(
            decoded(0xFF02_80E7),
            Instruction::Jalr {
                rd: x(1),
                rs1: x(5),
                offset: -16
            }
        );
    }

    #[test]
    fn fences() {
        let rw = FenceSet::from_bits(FenceSet::READ | FenceSet::WRITE);
        let iorw = FenceSet::from_bits(0b1111);
        // fence iorw, iorw
        assert_eq!(
            decoded(0x0FF0_000F),
            Instruction::Fence {
                mode: FenceMode::Normal,
                pred: iorw,
                succ: iorw
            }
        );
        // fence.tso
        assert_eq!(
            decoded(0x8330_000F),
            Instruction::Fence {
                mode: FenceMode::Tso,
                pred: rw,
                succ: rw
            }
        );
        // fence rw, w
        assert_eq!(
            decoded(0x0310_000F),
            Instruction::Fence {
                mode: FenceMode::Normal,
                pred: rw,
                succ: FenceSet::from_bits(FenceSet::WRITE)
            }
        );
    }

    #[test]
    fn fence_ignores_reserved_fields_as_the_spec_requires() {
        let iorw = FenceSet::from_bits(0b1111);
        let normal = Instruction::Fence {
            mode: FenceMode::Normal,
            pred: iorw,
            succ: iorw,
        };
        // Non-zero rd and rs1.
        assert_eq!(decoded(0x0FF5_0A8F), normal);
        // Reserved fm = 0001 is treated as a normal fence.
        assert_eq!(decoded(0x1FF0_000F), normal);
        // fm = TSO with sets other than RW,RW is a normal fence.
        assert_eq!(decoded(0x8FF0_000F), normal);
    }

    #[test]
    fn system_instructions() {
        let ecall = decode(0x0000_0073).unwrap();
        assert_eq!(*ecall.instruction(), Instruction::Ecall);
        assert_eq!(ecall.opcode(), Opcode::System);
        assert_eq!(ecall.format(), Format::I);
        assert_eq!(decoded(0x0010_0073), Instruction::Ebreak);
    }
}

mod invalid {
    use super::*;

    #[test]
    fn zero_and_all_ones_words_are_illegal() {
        assert_eq!(illegal(0x0000_0000), IllegalEncoding::ZeroInstruction);
        // Only the low parcel matters for the zero check.
        assert_eq!(illegal(0xFFFF_0000), IllegalEncoding::ZeroInstruction);
        assert_eq!(
            illegal(0xFFFF_FFFF),
            IllegalEncoding::ReservedLength(InstructionLength::Extended80OrLonger)
        );
    }

    #[test]
    fn non_32_bit_lengths_are_rejected() {
        // c.nop and c.li a0, 1: compressed, not supported.
        assert_eq!(unsupported(0x0000_0001), Extension::Compressed);
        assert_eq!(unsupported(0x0000_4505), Extension::Compressed);
        assert_eq!(unsupported(0x0000_0002), Extension::Compressed);
        assert_eq!(
            illegal(0x0000_001F),
            IllegalEncoding::ReservedLength(InstructionLength::Extended48)
        );
        assert_eq!(
            illegal(0x0000_003F),
            IllegalEncoding::ReservedLength(InstructionLength::Extended64)
        );
        assert_eq!(
            illegal(0x0000_007F),
            IllegalEncoding::ReservedLength(InstructionLength::Extended80OrLonger)
        );
    }

    #[test]
    fn reserved_major_opcodes() {
        assert_eq!(illegal(0x0000_006B), IllegalEncoding::ReservedOpcode);
        assert_eq!(illegal(0x0000_0077), IllegalEncoding::ReservedOpcode);
    }

    #[test]
    fn reserved_funct3_values() {
        assert_eq!(illegal(0x0000_7003), IllegalEncoding::ReservedFunct3); // LOAD 111 (ldu)
        for funct3 in 0b100..=0b111u32 {
            assert_eq!(
                illegal((funct3 << 12) | 0x23),
                IllegalEncoding::ReservedFunct3
            ); // STORE
        }
        assert_eq!(illegal(0x0000_2063), IllegalEncoding::ReservedFunct3); // BRANCH 010
        assert_eq!(illegal(0x0000_3063), IllegalEncoding::ReservedFunct3); // BRANCH 011
        for funct3 in 0b001..=0b111u32 {
            assert_eq!(
                illegal((funct3 << 12) | 0x67),
                IllegalEncoding::ReservedFunct3
            ); // JALR
        }
        for funct3 in [0b010u32, 0b011, 0b100, 0b110, 0b111] {
            assert_eq!(
                illegal((funct3 << 12) | 0x1B),
                IllegalEncoding::ReservedFunct3
            ); // OP-IMM-32
        }
        for funct3 in 0b010..=0b111u32 {
            assert_eq!(
                illegal((funct3 << 12) | 0x0F),
                IllegalEncoding::ReservedFunct3
            ); // MISC-MEM
        }
        assert_eq!(illegal(0x0000_403B), IllegalEncoding::ReservedFunct3); // OP-32 100
        assert_eq!(illegal(0x0000_4073), IllegalEncoding::ReservedFunct3); // SYSTEM 100
    }

    #[test]
    fn reserved_funct7_values() {
        // OP with funct7 = 0100000 on funct3 values other than SUB/SRA.
        assert_eq!(illegal(0x4000_1033), IllegalEncoding::ReservedFunct7);
        assert_eq!(illegal(0x4000_7033), IllegalEncoding::ReservedFunct7);
        // OP with an unassigned funct7.
        assert_eq!(illegal(0x8000_0033), IllegalEncoding::ReservedFunct7);
        assert_eq!(illegal(0xFE00_0033), IllegalEncoding::ReservedFunct7);
        // OP-32 with funct7 = 0100000 on SLLW's funct3, and an unassigned funct7.
        assert_eq!(illegal(0x4000_103B), IllegalEncoding::ReservedFunct7);
        assert_eq!(illegal(0x0400_003B), IllegalEncoding::ReservedFunct7);
    }

    #[test]
    fn reserved_shift_immediate_encodings() {
        // SLLI with a non-zero funct6.
        assert_eq!(illegal(0x4005_1513), IllegalEncoding::ReservedShiftEncoding);
        assert_eq!(illegal(0x8005_1513), IllegalEncoding::ReservedShiftEncoding);
        // SRLI/SRAI with an unassigned funct6.
        assert_eq!(illegal(0x8005_5513), IllegalEncoding::ReservedShiftEncoding);
        assert_eq!(illegal(0x6005_5513), IllegalEncoding::ReservedShiftEncoding);
        // SLLIW/SRLIW/SRAIW with shamt[5] set (inst[25]).
        assert_eq!(illegal(0x0205_151B), IllegalEncoding::ReservedShiftEncoding);
        assert_eq!(illegal(0x0205_551B), IllegalEncoding::ReservedShiftEncoding);
        assert_eq!(illegal(0x4205_551B), IllegalEncoding::ReservedShiftEncoding);
        // SLLIW with inst[30] set.
        assert_eq!(illegal(0x4005_151B), IllegalEncoding::ReservedShiftEncoding);
    }

    #[test]
    fn malformed_system_encodings() {
        // ECALL / EBREAK with non-zero rd or rs1.
        assert_eq!(
            illegal(0x0000_00F3),
            IllegalEncoding::ReservedSystemEncoding
        );
        assert_eq!(
            illegal(0x0000_8073),
            IllegalEncoding::ReservedSystemEncoding
        );
        assert_eq!(
            illegal(0x0010_00F3),
            IllegalEncoding::ReservedSystemEncoding
        );
        // Unassigned funct12 values.
        assert_eq!(
            illegal(0x0020_0073),
            IllegalEncoding::ReservedSystemEncoding
        );
        assert_eq!(
            illegal(0x8000_0073),
            IllegalEncoding::ReservedSystemEncoding
        );
        // MRET with non-zero rd.
        assert_eq!(
            illegal(0x3020_00F3),
            IllegalEncoding::ReservedSystemEncoding
        );
    }

    #[test]
    fn other_extensions_are_recognised_as_unsupported() {
        assert_eq!(unsupported(0x02B5_0533), Extension::MultiplyDivide); // mul a0, a0, a1
        assert_eq!(unsupported(0x02B5_4533), Extension::MultiplyDivide); // div
        assert_eq!(unsupported(0x02B5_053B), Extension::MultiplyDivide); // mulw
        assert_eq!(unsupported(0x02B5_753B), Extension::MultiplyDivide); // remuw
        assert_eq!(illegal(0x02B5_153B), IllegalEncoding::ReservedFunct7); // no MUL-W at funct3 001
        assert_eq!(unsupported(0x1005_25AF), Extension::Atomic); // lr.w a1, (a0)
        assert_eq!(unsupported(0x0005_2507), Extension::FloatingPoint); // flw fa0, 0(a0)
        assert_eq!(unsupported(0x00A5_2027), Extension::FloatingPoint); // fsw
        assert_eq!(unsupported(0x0000_0053), Extension::FloatingPoint); // OP-FP
        assert_eq!(unsupported(0x0000_0043), Extension::FloatingPoint); // fmadd
        assert_eq!(unsupported(0x0000_0057), Extension::Vector);
        assert_eq!(unsupported(0x3000_2573), Extension::Zicsr); // csrr a0, mstatus
        assert_eq!(unsupported(0x3400_9073), Extension::Zicsr); // csrw mscratch, ra
        assert_eq!(unsupported(0x0000_100F), Extension::Zifencei); // fence.i
        assert_eq!(unsupported(0x3020_0073), Extension::Privileged); // mret
        assert_eq!(unsupported(0x1020_0073), Extension::Privileged); // sret
        assert_eq!(unsupported(0x1050_0073), Extension::Privileged); // wfi
        assert_eq!(unsupported(0x1200_0073), Extension::Privileged); // sfence.vma
        assert_eq!(unsupported(0x0000_000B), Extension::Custom); // custom-0
        assert_eq!(unsupported(0x0000_007B), Extension::Custom); // custom-3
    }

    #[test]
    fn errors_render_readably() {
        let error = decode(0x02B5_0533).unwrap_err();
        assert_eq!(
            error.to_string(),
            "cannot decode 0x02b50533: unsupported instruction (M extension)"
        );
        let error = decode(0).unwrap_err();
        assert_eq!(
            error.to_string(),
            "cannot decode 0x00000000: illegal instruction (all-zero instruction)"
        );
    }
}

mod display {
    use super::*;

    #[test]
    fn instructions_render_in_assembler_syntax() {
        let cases = [
            (0x4020_81B3, "sub x3, x1, x2"),
            (0xFF01_0113, "addi x2, x2, -16"),
            (0x43F5_5513, "srai x10, x10, 63"),
            (0xFFF5_051B, "addiw x10, x10, -1"),
            (0x01F5_151B, "slliw x10, x10, 31"),
            (0x1234_5537, "lui x10, 0x12345"),
            (0x0081_3503, "ld x10, 8(x2)"),
            (0x0011_3423, "sd x1, 8(x2)"),
            (0xFEB5_1EE3, "bne x10, x11, -4"),
            (0xFFDF_F06F, "jal x0, -4"),
            (0x0000_8067, "jalr x0, 0(x1)"),
            (0x0FF0_000F, "fence iorw, iorw"),
            (0x8330_000F, "fence.tso"),
            (0x0000_0073, "ecall"),
            (0x0010_0073, "ebreak"),
        ];
        for (raw, text) in cases {
            assert_eq!(decode(raw).unwrap().to_string(), text, "{raw:#010x}");
        }
    }
}
