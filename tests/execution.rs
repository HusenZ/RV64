//! M2 execution tests: architectural effects of each RV64I instruction,
//! observed through registers, memory, the program counter and the CPU's
//! execution state.

mod common;

use common::*;
use rv64emu::decoder::{
    AluImmOp, AluOp, BranchCondition, DecodeErrorKind, Extension, IllegalEncoding, LoadOp, ShiftOp,
    StoreOp, WordOp,
};
use rv64emu::{ExecutionError, ExecutionState, MemoryError, RunExit, StepOutcome, StopReason};

const MIN: u64 = i64::MIN as u64;
const MAX: u64 = i64::MAX as u64;
const NEG_ONE: u64 = u64::MAX;

/// `op x3, x1, x2` with `x1 = lhs`, `x2 = rhs`.
fn eval_op(alu: AluOp, lhs: u64, rhs: u64) -> u64 {
    reg(&run(&[op(alu, 3, 1, 2), ECALL], &[(1, lhs), (2, rhs)]), 3)
}

/// `opi x3, x1, imm` with `x1 = lhs`.
fn eval_imm(alu: AluImmOp, lhs: u64, imm: i32) -> u64 {
    reg(&run(&[op_imm(alu, 3, 1, imm), ECALL], &[(1, lhs)]), 3)
}

/// `opw x3, x1, x2` with `x1 = lhs`, `x2 = rhs`.
fn eval_word(alu: WordOp, lhs: u64, rhs: u64) -> u64 {
    reg(
        &run(&[op_word(alu, 3, 1, 2), ECALL], &[(1, lhs), (2, rhs)]),
        3,
    )
}

fn eval_shift_imm(shift: ShiftOp, value: u64, shamt: u8) -> u64 {
    reg(
        &run(&[shift_imm(shift, 3, 1, shamt), ECALL], &[(1, value)]),
        3,
    )
}

fn eval_shift_imm_word(shift: ShiftOp, value: u64, shamt: u8) -> u64 {
    reg(
        &run(&[shift_imm_word(shift, 3, 1, shamt), ECALL], &[(1, value)]),
        3,
    )
}

/// Address of the `index`-th instruction of a program.
fn at(index: u64) -> u64 {
    RAM_BASE + 4 * index
}

mod registers {
    use super::*;

    #[test]
    fn every_register_except_x0_is_independently_writable() {
        let mut program: Vec<u32> = (1..32u8).map(|i| addi(i, 0, i32::from(i) * 10)).collect();
        program.push(ECALL);
        let cpu = run(&program, &[]);
        assert_eq!(reg(&cpu, 0), 0);
        for i in 1..32u8 {
            assert_eq!(reg(&cpu, i), u64::from(i) * 10, "x{i}");
        }
    }

    #[test]
    fn x0_is_unchanged_by_every_kind_of_write() {
        let program = [
            addi(0, 0, 5),
            lui(0, 0xFFFFF),
            auipc(0, 1),
            op(AluOp::Sub, 0, 0, 1),
            shift_imm(ShiftOp::Sll, 0, 1, 3),
            addiw(0, 1, -1),
            op_word(WordOp::Add, 0, 1, 1),
            load(LoadOp::Ld, 0, 10, 0),
            jal(0, 4),
            jalr(0, 11, 0),
            ECALL,
        ];
        // x11 holds the address of the ECALL so the JALR lands on it.
        let cpu = run(&program, &[(1, 0x1234), (10, DATA), (11, at(10))]);
        assert_eq!(reg(&cpu, 0), 0);
        assert_eq!(cpu.registers().snapshot()[0], 0);
        assert_eq!(cpu.pc(), at(10));
        assert_eq!(cpu.instructions_retired(), 10);
    }

    #[test]
    fn x0_reads_as_zero_as_a_source() {
        let cpu = run(
            &[addi(0, 0, 7), op(AluOp::Add, 5, 0, 0), addi(6, 0, 1), ECALL],
            &[],
        );
        assert_eq!(reg(&cpu, 5), 0);
        assert_eq!(reg(&cpu, 6), 1);
    }

    #[test]
    fn host_writes_to_x0_are_discarded() {
        let mut cpu = machine(&[ECALL]);
        cpu.set_register(x(0), 99);
        cpu.set_register(x(31), 99);
        assert_eq!(reg(&cpu, 0), 0);
        assert_eq!(reg(&cpu, 31), 99);
    }

    #[test]
    fn destination_may_equal_a_source() {
        let cpu = run(
            &[op(AluOp::Add, 1, 1, 1), addi(2, 2, -3), ECALL],
            &[(1, 21), (2, 3)],
        );
        assert_eq!(reg(&cpu, 1), 42);
        assert_eq!(reg(&cpu, 2), 0);
    }
}

mod arithmetic {
    use super::*;

    #[test]
    fn add_and_sub_wrap_at_64_bits() {
        assert_eq!(eval_op(AluOp::Add, 2, 3), 5);
        assert_eq!(eval_op(AluOp::Add, MAX, 1), MIN);
        assert_eq!(eval_op(AluOp::Add, NEG_ONE, 1), 0);
        assert_eq!(eval_op(AluOp::Add, NEG_ONE, NEG_ONE), NEG_ONE - 1);
        assert_eq!(eval_op(AluOp::Sub, 5, 3), 2);
        assert_eq!(eval_op(AluOp::Sub, 0, 1), NEG_ONE);
        assert_eq!(eval_op(AluOp::Sub, MIN, 1), MAX);
        assert_eq!(eval_op(AluOp::Sub, 0, MIN), MIN);
    }

    #[test]
    fn signed_and_unsigned_comparisons() {
        assert_eq!(eval_op(AluOp::Slt, NEG_ONE, 1), 1);
        assert_eq!(eval_op(AluOp::Sltu, NEG_ONE, 1), 0);
        assert_eq!(eval_op(AluOp::Slt, 1, NEG_ONE), 0);
        assert_eq!(eval_op(AluOp::Sltu, 1, NEG_ONE), 1);
        assert_eq!(eval_op(AluOp::Slt, MIN, MAX), 1);
        assert_eq!(eval_op(AluOp::Sltu, MIN, MAX), 0);
        assert_eq!(eval_op(AluOp::Slt, 0, 0), 0);
        assert_eq!(eval_op(AluOp::Sltu, 0, 0), 0);
        // snez: sltu rd, x0, rs2
        assert_eq!(
            reg(&run(&[op(AluOp::Sltu, 3, 0, 2), ECALL], &[(2, 77)]), 3),
            1
        );
    }

    #[test]
    fn bitwise_operations() {
        let a = 0xF0F0_F0F0_0000_FFFF;
        let b = 0xFF00_FF00_FFFF_0000;
        assert_eq!(eval_op(AluOp::Xor, a, b), a ^ b);
        assert_eq!(eval_op(AluOp::Or, a, b), a | b);
        assert_eq!(eval_op(AluOp::And, a, b), a & b);
        assert_eq!(eval_op(AluOp::Xor, a, a), 0);
    }

    #[test]
    fn immediates_are_sign_extended_to_64_bits() {
        assert_eq!(eval_imm(AluImmOp::Add, 10, -11), NEG_ONE);
        assert_eq!(eval_imm(AluImmOp::Add, 0, 2047), 2047);
        assert_eq!(eval_imm(AluImmOp::Add, 0, -2048), (-2048i64) as u64);
        assert_eq!(eval_imm(AluImmOp::Add, MAX, 1), MIN);
        // not: xori rd, rs1, -1
        assert_eq!(eval_imm(AluImmOp::Xor, 0x1234, -1), !0x1234);
        // ori/andi with negative immediates affect the upper 52 bits.
        assert_eq!(eval_imm(AluImmOp::Or, 0, -2048), 0xFFFF_FFFF_FFFF_F800);
        assert_eq!(
            eval_imm(AluImmOp::And, NEG_ONE, -2048),
            0xFFFF_FFFF_FFFF_F800
        );
        assert_eq!(eval_imm(AluImmOp::And, NEG_ONE, 0x7FF), 0x7FF);
    }

    #[test]
    fn immediate_comparisons() {
        assert_eq!(eval_imm(AluImmOp::Slt, NEG_ONE, 0), 1);
        assert_eq!(eval_imm(AluImmOp::Slt, 0, -1), 0);
        assert_eq!(eval_imm(AluImmOp::Slt, MIN, -2048), 1);
        // seqz: sltiu rd, rs1, 1
        assert_eq!(eval_imm(AluImmOp::Sltu, 0, 1), 1);
        assert_eq!(eval_imm(AluImmOp::Sltu, 5, 1), 0);
        // SLTIU sign-extends then compares unsigned: -1 is the largest value.
        assert_eq!(eval_imm(AluImmOp::Sltu, MAX, -1), 1);
        assert_eq!(eval_imm(AluImmOp::Sltu, NEG_ONE, -1), 0);
    }
}

mod shifts {
    use super::*;

    #[test]
    fn register_shifts_use_the_low_six_bits_of_rs2() {
        assert_eq!(eval_op(AluOp::Sll, 1, 0), 1);
        assert_eq!(eval_op(AluOp::Sll, 1, 63), MIN);
        assert_eq!(eval_op(AluOp::Sll, 1, 64), 1);
        assert_eq!(eval_op(AluOp::Sll, 1, 65), 2);
        assert_eq!(eval_op(AluOp::Sll, 3, NEG_ONE), MIN);
        assert_eq!(eval_op(AluOp::Srl, MIN, 63), 1);
        assert_eq!(eval_op(AluOp::Srl, NEG_ONE, 64), NEG_ONE);
        assert_eq!(eval_op(AluOp::Srl, NEG_ONE, 4), 0x0FFF_FFFF_FFFF_FFFF);
        assert_eq!(eval_op(AluOp::Sra, MIN, 63), NEG_ONE);
        assert_eq!(eval_op(AluOp::Sra, MIN, 4), 0xF800_0000_0000_0000);
        assert_eq!(eval_op(AluOp::Sra, MAX, 62), 1);
        assert_eq!(eval_op(AluOp::Sra, 0x8000, 128 + 15), 1);
    }

    #[test]
    fn immediate_shifts_cover_0_to_63() {
        assert_eq!(eval_shift_imm(ShiftOp::Sll, 1, 63), MIN);
        assert_eq!(
            eval_shift_imm(ShiftOp::Sll, NEG_ONE, 32),
            0xFFFF_FFFF_0000_0000
        );
        assert_eq!(eval_shift_imm(ShiftOp::Srl, NEG_ONE, 63), 1);
        assert_eq!(eval_shift_imm(ShiftOp::Srl, MIN, 32), 0x8000_0000);
        assert_eq!(eval_shift_imm(ShiftOp::Sra, MIN, 63), NEG_ONE);
        assert_eq!(eval_shift_imm(ShiftOp::Sra, MIN, 32), 0xFFFF_FFFF_8000_0000);
        assert_eq!(eval_shift_imm(ShiftOp::Sra, 0x40, 6), 1);
        for shift in [ShiftOp::Sll, ShiftOp::Srl, ShiftOp::Sra] {
            assert_eq!(eval_shift_imm(shift, 0xDEAD_BEEF, 0), 0xDEAD_BEEF);
        }
    }
}

mod word_operations {
    use super::*;

    #[test]
    fn addw_and_subw_sign_extend_32_bit_results() {
        assert_eq!(
            eval_word(WordOp::Add, 0x7FFF_FFFF, 1),
            0xFFFF_FFFF_8000_0000
        );
        assert_eq!(eval_word(WordOp::Add, 0xFFFF_FFFF, 1), 0);
        assert_eq!(eval_word(WordOp::Add, 1, 2), 3);
        assert_eq!(eval_word(WordOp::Sub, 0, 1), NEG_ONE);
        assert_eq!(eval_word(WordOp::Sub, 0x8000_0000, 1), 0x7FFF_FFFF);
    }

    #[test]
    fn word_operations_ignore_upper_source_bits() {
        assert_eq!(
            eval_word(WordOp::Add, 0xAAAA_AAAA_0000_0001, 0x5555_5555_0000_0002),
            3
        );
        assert_eq!(eval_word(WordOp::Sll, 0xFFFF_FFFF_0000_0001, 4), 0x10);
        assert_eq!(eval_word(WordOp::Srl, 0x1234_5678_0000_0010, 4), 1);
    }

    #[test]
    fn word_shifts_use_the_low_five_bits() {
        assert_eq!(eval_word(WordOp::Sll, 1, 31), 0xFFFF_FFFF_8000_0000);
        assert_eq!(eval_word(WordOp::Sll, 1, 32), 1);
        assert_eq!(eval_word(WordOp::Sll, 1, 33), 2);
        // SRLW by zero still sign-extends bit 31 of the 32-bit result.
        assert_eq!(
            eval_word(WordOp::Srl, 0x8000_0000, 0),
            0xFFFF_FFFF_8000_0000
        );
        assert_eq!(eval_word(WordOp::Srl, 0x8000_0000, 1), 0x4000_0000);
        assert_eq!(eval_word(WordOp::Srl, 0xFFFF_FFFF, 31), 1);
        assert_eq!(eval_word(WordOp::Sra, 0x8000_0000, 31), NEG_ONE);
        assert_eq!(
            eval_word(WordOp::Sra, 0x8000_0000, 32),
            0xFFFF_FFFF_8000_0000
        );
        assert_eq!(eval_word(WordOp::Sra, 0x7FFF_FFFF, 30), 1);
    }

    #[test]
    fn addiw_sign_extends() {
        // sext.w = addiw rd, rs1, 0
        let sext = |value| reg(&run(&[addiw(3, 1, 0), ECALL], &[(1, value)]), 3);
        assert_eq!(sext(0x0000_0000_8000_0000), 0xFFFF_FFFF_8000_0000);
        assert_eq!(sext(0xFFFF_FFFF_7FFF_FFFF), 0x7FFF_FFFF);
        assert_eq!(reg(&run(&[addiw(3, 1, -1), ECALL], &[(1, 0)]), 3), NEG_ONE);
        assert_eq!(
            reg(&run(&[addiw(3, 1, 1), ECALL], &[(1, 0x7FFF_FFFF)]), 3),
            0xFFFF_FFFF_8000_0000
        );
    }

    #[test]
    fn word_immediate_shifts() {
        assert_eq!(
            eval_shift_imm_word(ShiftOp::Sll, 1, 31),
            0xFFFF_FFFF_8000_0000
        );
        assert_eq!(
            eval_shift_imm_word(ShiftOp::Sll, 0xFFFF_FFFF_0000_0003, 1),
            6
        );
        assert_eq!(
            eval_shift_imm_word(ShiftOp::Srl, 0x8000_0000, 0),
            0xFFFF_FFFF_8000_0000
        );
        assert_eq!(eval_shift_imm_word(ShiftOp::Srl, 0x8000_0000, 31), 1);
        assert_eq!(eval_shift_imm_word(ShiftOp::Srl, NEG_ONE, 1), 0x7FFF_FFFF);
        assert_eq!(eval_shift_imm_word(ShiftOp::Sra, 0x8000_0000, 31), NEG_ONE);
        assert_eq!(
            eval_shift_imm_word(ShiftOp::Sra, 0x0000_0000_C000_0000, 1),
            0xFFFF_FFFF_E000_0000
        );
    }
}

mod upper_immediates {
    use super::*;

    #[test]
    fn lui_sign_extends_bit_31() {
        assert_eq!(reg(&run(&[lui(5, 0x12345), ECALL], &[]), 5), 0x1234_5000);
        assert_eq!(
            reg(&run(&[lui(5, 0x80000), ECALL], &[]), 5),
            0xFFFF_FFFF_8000_0000
        );
        assert_eq!(
            reg(&run(&[lui(5, 0xFFFFF), ECALL], &[]), 5),
            0xFFFF_FFFF_FFFF_F000
        );
        assert_eq!(reg(&run(&[lui(5, 0x7FFFF), ECALL], &[]), 5), 0x7FFF_F000);
    }

    #[test]
    fn auipc_adds_to_its_own_address() {
        let cpu = run(
            &[
                addi(0, 0, 0),
                auipc(5, 0),
                auipc(6, 1),
                auipc(7, 0xFFFFF),
                auipc(8, 0x80000),
                ECALL,
            ],
            &[],
        );
        assert_eq!(reg(&cpu, 5), at(1));
        assert_eq!(reg(&cpu, 6), at(2) + 0x1000);
        assert_eq!(reg(&cpu, 7), at(3) - 0x1000);
        assert_eq!(reg(&cpu, 8), at(4).wrapping_sub(0x8000_0000));
    }

    #[test]
    fn lui_addi_builds_32_bit_constants() {
        // li a0, 0x12345FFF needs a rounded-up LUI because ADDI sign-extends.
        let cpu = run(&[lui(10, 0x12346), addi(10, 10, -1), ECALL], &[]);
        assert_eq!(reg(&cpu, 10), 0x1234_5FFF);
    }
}

mod loads_and_stores {
    use super::*;

    fn with_data(bytes: &[u8], program: &[u32]) -> rv64emu::Cpu {
        let mut cpu = machine(program);
        cpu.memory_mut().write_bytes(DATA, bytes).unwrap();
        cpu.set_register(x(10), DATA);
        assert_eq!(cpu.run(STEP_LIMIT), Ok(RunExit::EnvironmentCall));
        cpu
    }

    #[test]
    fn loads_sign_or_zero_extend() {
        let bytes = [
            0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x7F, 0x7F, 0x7F, 0x7F,
        ];
        let program = [
            load(LoadOp::Lb, 1, 10, 0),
            load(LoadOp::Lbu, 2, 10, 0),
            load(LoadOp::Lh, 3, 10, 0),
            load(LoadOp::Lhu, 4, 10, 0),
            load(LoadOp::Lw, 5, 10, 0),
            load(LoadOp::Lwu, 6, 10, 0),
            load(LoadOp::Ld, 7, 10, 0),
            load(LoadOp::Lb, 8, 10, 8),
            load(LoadOp::Lh, 9, 10, 8),
            load(LoadOp::Lw, 11, 10, 8),
            ECALL,
        ];
        let cpu = with_data(&bytes, &program);
        assert_eq!(reg(&cpu, 1), 0xFFFF_FFFF_FFFF_FF80);
        assert_eq!(reg(&cpu, 2), 0x80);
        assert_eq!(reg(&cpu, 3), 0xFFFF_FFFF_FFFF_8180);
        assert_eq!(reg(&cpu, 4), 0x8180);
        assert_eq!(reg(&cpu, 5), 0xFFFF_FFFF_8382_8180);
        assert_eq!(reg(&cpu, 6), 0x8382_8180);
        assert_eq!(reg(&cpu, 7), 0x8786_8584_8382_8180);
        assert_eq!(reg(&cpu, 8), 0x7F);
        assert_eq!(reg(&cpu, 9), 0x7F7F);
        assert_eq!(reg(&cpu, 11), 0x7F7F_7F7F);
    }

    #[test]
    fn stores_are_little_endian() {
        let program = [store(StoreOp::Sd, 1, 10, 0), ECALL];
        let cpu = run(&program, &[(1, 0x0102_0304_0506_0708), (10, DATA)]);
        assert_eq!(
            cpu.memory().read_bytes(DATA, 8).unwrap(),
            &[0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01]
        );
    }

    #[test]
    fn narrow_stores_write_only_their_bytes() {
        let program = [
            store(StoreOp::Sb, 1, 10, 0),
            store(StoreOp::Sh, 1, 10, 8),
            store(StoreOp::Sw, 1, 10, 16),
            ECALL,
        ];
        let mut cpu = machine(&program);
        cpu.memory_mut().write_bytes(DATA, &[0xEE; 24]).unwrap();
        cpu.set_register(x(1), 0x1122_3344_5566_7788);
        cpu.set_register(x(10), DATA);
        assert_eq!(cpu.run(STEP_LIMIT), Ok(RunExit::EnvironmentCall));
        let mem = cpu.memory();
        assert_eq!(
            mem.read_bytes(DATA, 8).unwrap(),
            &[0x88, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE]
        );
        assert_eq!(
            mem.read_bytes(DATA + 8, 8).unwrap(),
            &[0x88, 0x77, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE]
        );
        assert_eq!(
            mem.read_bytes(DATA + 16, 8).unwrap(),
            &[0x88, 0x77, 0x66, 0x55, 0xEE, 0xEE, 0xEE, 0xEE]
        );
    }

    #[test]
    fn store_load_round_trip_at_every_width() {
        let value = 0xFEDC_BA98_7654_3210u64;
        let program = [
            store(StoreOp::Sd, 1, 10, 0),
            store(StoreOp::Sw, 1, 10, 8),
            store(StoreOp::Sh, 1, 10, 16),
            store(StoreOp::Sb, 1, 10, 24),
            load(LoadOp::Ld, 2, 10, 0),
            load(LoadOp::Lwu, 3, 10, 8),
            load(LoadOp::Lhu, 4, 10, 16),
            load(LoadOp::Lbu, 5, 10, 24),
            load(LoadOp::Lw, 6, 10, 8),
            ECALL,
        ];
        let cpu = run(&program, &[(1, value), (10, DATA)]);
        assert_eq!(reg(&cpu, 2), value);
        assert_eq!(reg(&cpu, 3), 0x7654_3210);
        assert_eq!(reg(&cpu, 4), 0x3210);
        assert_eq!(reg(&cpu, 5), 0x10);
        assert_eq!(reg(&cpu, 6), 0x7654_3210);
    }

    #[test]
    fn offsets_are_signed() {
        let program = [
            store(StoreOp::Sd, 1, 10, -16),
            load(LoadOp::Ld, 2, 11, 2047),
            ECALL,
        ];
        let cpu = run(&program, &[(1, 0xABCD), (10, DATA + 16), (11, DATA - 2047)]);
        assert_eq!(cpu.memory().read_u64(DATA).unwrap(), 0xABCD);
        assert_eq!(reg(&cpu, 2), 0xABCD);
    }

    #[test]
    fn misaligned_accesses_complete() {
        let program = [
            store(StoreOp::Sd, 1, 10, 3),
            load(LoadOp::Lw, 2, 10, 5),
            ECALL,
        ];
        let cpu = run(&program, &[(1, 0x8877_6655_4433_2211), (10, DATA)]);
        assert_eq!(
            cpu.memory().read_u64(DATA + 3).unwrap(),
            0x8877_6655_4433_2211
        );
        assert_eq!(reg(&cpu, 2), 0x0000_0000_6655_4433);
    }

    #[test]
    fn out_of_bounds_load_faults_precisely() {
        let end = RAM_BASE + RAM_SIZE as u64;
        let mut cpu = machine(&[addi(1, 0, 1), load(LoadOp::Ld, 2, 10, -4), ECALL]);
        cpu.set_register(x(2), 0x5555);
        cpu.set_register(x(10), end);
        assert_eq!(cpu.step(), Ok(StepOutcome::Retired));

        let expected = ExecutionError::LoadAccessFault {
            pc: at(1),
            source: MemoryError::OutOfBounds {
                address: end - 4,
                size: 8,
            },
        };
        assert_eq!(cpu.step(), Err(expected));
        assert_eq!(cpu.pc(), at(1));
        assert_eq!(reg(&cpu, 2), 0x5555);
        assert_eq!(cpu.instructions_retired(), 1);
        assert_eq!(
            cpu.state(),
            ExecutionState::Stopped(StopReason::Fault(expected))
        );
    }

    #[test]
    fn out_of_bounds_store_writes_nothing() {
        let end = RAM_BASE + RAM_SIZE as u64;
        let mut cpu = machine(&[store(StoreOp::Sd, 1, 10, 0), ECALL]);
        cpu.set_register(x(1), NEG_ONE);
        cpu.set_register(x(10), end - 4);
        let before = cpu.memory().clone();
        assert_eq!(
            cpu.step(),
            Err(ExecutionError::StoreAccessFault {
                pc: RAM_BASE,
                source: MemoryError::OutOfBounds {
                    address: end - 4,
                    size: 8
                },
            })
        );
        assert_eq!(cpu.memory(), &before);
        assert_eq!(cpu.pc(), RAM_BASE);
    }

    #[test]
    fn accesses_below_ram_fault() {
        let cpu_error = |program: &[u32]| {
            let mut cpu = machine(program);
            cpu.set_register(x(10), RAM_BASE);
            cpu.step().unwrap_err()
        };
        assert_eq!(
            cpu_error(&[load(LoadOp::Lb, 1, 10, -1)]),
            ExecutionError::LoadAccessFault {
                pc: RAM_BASE,
                source: MemoryError::OutOfBounds {
                    address: RAM_BASE - 1,
                    size: 1
                },
            }
        );
        assert_eq!(
            cpu_error(&[store(StoreOp::Sh, 1, 10, -2)]),
            ExecutionError::StoreAccessFault {
                pc: RAM_BASE,
                source: MemoryError::OutOfBounds {
                    address: RAM_BASE - 2,
                    size: 2
                },
            }
        );
    }

    #[test]
    fn effective_address_wraps_modulo_2_64() {
        // u64::MAX + 1 wraps to address 0, which is outside RAM.
        let mut cpu = machine(&[load(LoadOp::Lbu, 1, 10, 1)]);
        cpu.set_register(x(10), NEG_ONE);
        assert_eq!(
            cpu.step(),
            Err(ExecutionError::LoadAccessFault {
                pc: RAM_BASE,
                source: MemoryError::OutOfBounds {
                    address: 0,
                    size: 1
                },
            })
        );
        // With RAM at address 0, base 2^64 - 8 plus offset 0x18 wraps to
        // address 0x10 and the access succeeds there.
        let mut memory = rv64emu::Memory::new(0, 0x1000).unwrap();
        memory.write_u64(0x10, 0x99).unwrap();
        memory
            .write_u32(0x100, load(LoadOp::Ld, 1, 10, 0x18))
            .unwrap();
        memory.write_u32(0x104, ECALL).unwrap();
        let mut cpu = rv64emu::Cpu::new(memory, 0x100);
        cpu.set_register(x(10), 8u64.wrapping_neg());
        assert_eq!(cpu.run(STEP_LIMIT), Ok(RunExit::EnvironmentCall));
        assert_eq!(reg(&cpu, 1), 0x99);
    }
}

mod branches {
    use super::*;

    /// Runs `b<cond> x1, x2, +8; addi x3, x0, 1; ecall` and reports whether
    /// the branch skipped the ADDI.
    fn taken(cond: BranchCondition, lhs: u64, rhs: u64) -> bool {
        let cpu = run(
            &[branch(cond, 1, 2, 8), addi(3, 0, 1), ECALL],
            &[(1, lhs), (2, rhs)],
        );
        assert_eq!(cpu.pc(), at(2));
        reg(&cpu, 3) == 0
    }

    #[test]
    fn equality_conditions() {
        assert!(taken(BranchCondition::Eq, 5, 5));
        assert!(!taken(BranchCondition::Eq, 5, 6));
        assert!(taken(BranchCondition::Eq, NEG_ONE, NEG_ONE));
        assert!(!taken(BranchCondition::Ne, 0, 0));
        assert!(taken(BranchCondition::Ne, 0, MIN));
    }

    #[test]
    fn signed_conditions() {
        assert!(taken(BranchCondition::Lt, NEG_ONE, 0));
        assert!(taken(BranchCondition::Lt, MIN, MAX));
        assert!(!taken(BranchCondition::Lt, MAX, MIN));
        assert!(!taken(BranchCondition::Lt, 3, 3));
        assert!(taken(BranchCondition::Ge, 3, 3));
        assert!(taken(BranchCondition::Ge, 0, NEG_ONE));
        assert!(!taken(BranchCondition::Ge, MIN, 0));
    }

    #[test]
    fn unsigned_conditions() {
        assert!(!taken(BranchCondition::Ltu, NEG_ONE, 0));
        assert!(taken(BranchCondition::Ltu, 0, NEG_ONE));
        assert!(taken(BranchCondition::Ltu, MAX, MIN));
        assert!(!taken(BranchCondition::Ltu, 3, 3));
        assert!(taken(BranchCondition::Geu, 3, 3));
        assert!(taken(BranchCondition::Geu, NEG_ONE, 0));
        assert!(!taken(BranchCondition::Geu, 0, 1));
    }

    #[test]
    fn backward_branch_loops() {
        // x1 = 5; do { x2 += 3; x1 -= 1 } while (x1 != 0)
        let program = [
            addi(1, 0, 5),
            addi(2, 2, 3),
            addi(1, 1, -1),
            branch(BranchCondition::Ne, 1, 0, -8),
            ECALL,
        ];
        let cpu = run(&program, &[]);
        assert_eq!(reg(&cpu, 2), 15);
        assert_eq!(cpu.instructions_retired(), 1 + 5 * 3);
    }

    #[test]
    fn misaligned_target_faults_only_when_taken() {
        let not_taken = run(&[branch(BranchCondition::Ne, 0, 0, 2), ECALL], &[]);
        assert_eq!(not_taken.pc(), at(1));

        let mut cpu = machine(&[branch(BranchCondition::Eq, 0, 0, 2), ECALL]);
        assert_eq!(
            cpu.step(),
            Err(ExecutionError::MisalignedInstructionAddress {
                pc: RAM_BASE,
                target: RAM_BASE + 2
            })
        );
        assert_eq!(cpu.pc(), RAM_BASE);
    }
}

mod jumps {
    use super::*;

    #[test]
    fn jal_links_and_jumps() {
        let program = [jal(1, 12), addi(5, 0, 1), addi(5, 0, 2), ECALL];
        let cpu = run(&program, &[]);
        assert_eq!(reg(&cpu, 1), at(1));
        assert_eq!(reg(&cpu, 5), 0);
        assert_eq!(cpu.pc(), at(3));
    }

    #[test]
    fn jal_backwards() {
        // 0: jal x0, +12  -> 3
        // 1: addi x6, x0, 6
        // 2: ecall
        // 3: jal x7, -8   -> 1
        let program = [jal(0, 12), addi(6, 0, 6), ECALL, jal(7, -8)];
        let cpu = run(&program, &[]);
        assert_eq!(reg(&cpu, 6), 6);
        assert_eq!(reg(&cpu, 7), at(4));
        assert_eq!(cpu.pc(), at(2));
    }

    #[test]
    fn jal_to_misaligned_target_faults_without_linking() {
        let mut cpu = machine(&[jal(1, 6)]);
        assert_eq!(
            cpu.step(),
            Err(ExecutionError::MisalignedInstructionAddress {
                pc: RAM_BASE,
                target: RAM_BASE + 6
            })
        );
        assert_eq!(reg(&cpu, 1), 0);
        assert_eq!(cpu.pc(), RAM_BASE);
    }

    #[test]
    fn jalr_clears_bit_zero_of_the_target() {
        let program = [jalr(1, 5, 1), addi(6, 0, 1), ECALL];
        // rs1 + 1 = at(2) + 1, LSB cleared -> at(2).
        let cpu = run(&program, &[(5, at(2))]);
        assert_eq!(reg(&cpu, 6), 0);
        assert_eq!(reg(&cpu, 1), at(1));
        assert_eq!(cpu.pc(), at(2));
    }

    #[test]
    fn jalr_with_negative_offset_and_rd_equal_rs1() {
        let program = [jalr(5, 5, -16), addi(6, 0, 1), ECALL];
        let cpu = run(&program, &[(5, at(2) + 16)]);
        assert_eq!(reg(&cpu, 5), at(1));
        assert_eq!(reg(&cpu, 6), 0);
    }

    #[test]
    fn jalr_to_misaligned_target_faults_without_linking() {
        let mut cpu = machine(&[jalr(1, 5, 2)]);
        cpu.set_register(x(5), RAM_BASE);
        assert_eq!(
            cpu.step(),
            Err(ExecutionError::MisalignedInstructionAddress {
                pc: RAM_BASE,
                target: RAM_BASE + 2
            })
        );
        assert_eq!(reg(&cpu, 1), 0);
    }

    #[test]
    fn call_and_return() {
        // 0: jal ra, +12 (func) | 1: addi x6, x0, 1 | 2: ecall
        // 3: func: addi x5, x0, 42 | 4: ret
        let program = [
            jal(1, 12),
            addi(6, 0, 1),
            ECALL,
            addi(5, 0, 42),
            jalr(0, 1, 0),
        ];
        let cpu = run(&program, &[]);
        assert_eq!(reg(&cpu, 5), 42);
        assert_eq!(reg(&cpu, 6), 1);
        assert_eq!(cpu.pc(), at(2));
        assert_eq!(cpu.instructions_retired(), 4);
    }
}

mod stepping {
    use super::*;

    #[test]
    fn step_advances_the_pc_and_retires() {
        let mut cpu = machine(&[addi(1, 0, 1), addi(2, 0, 2), ECALL]);
        assert_eq!(cpu.pc(), RAM_BASE);
        assert_eq!(cpu.step(), Ok(StepOutcome::Retired));
        assert_eq!(
            (cpu.pc(), reg(&cpu, 1), cpu.instructions_retired()),
            (at(1), 1, 1)
        );
        assert_eq!(cpu.step(), Ok(StepOutcome::Retired));
        assert_eq!(
            (cpu.pc(), reg(&cpu, 2), cpu.instructions_retired()),
            (at(2), 2, 2)
        );
        assert_eq!(cpu.state(), ExecutionState::Running);
    }

    #[test]
    fn ecall_stops_without_retiring() {
        let mut cpu = machine(&[addi(17, 0, 93), ECALL, addi(1, 0, 1), ECALL]);
        assert_eq!(cpu.step(), Ok(StepOutcome::Retired));
        assert_eq!(cpu.step(), Ok(StepOutcome::EnvironmentCall));
        assert_eq!(cpu.pc(), at(1));
        assert_eq!(cpu.instructions_retired(), 1);
        assert_eq!(
            cpu.state(),
            ExecutionState::Stopped(StopReason::EnvironmentCall)
        );
        assert_eq!(reg(&cpu, 17), 93);

        // A stopped CPU refuses to step and changes nothing.
        assert_eq!(cpu.step(), Err(ExecutionError::NotRunning));
        assert_eq!(cpu.run(10), Err(ExecutionError::NotRunning));
        assert_eq!(cpu.pc(), at(1));
        assert_eq!(
            cpu.state(),
            ExecutionState::Stopped(StopReason::EnvironmentCall)
        );

        // The host services the call and resumes after it.
        cpu.set_pc(cpu.pc() + 4);
        cpu.resume();
        assert_eq!(cpu.run(STEP_LIMIT), Ok(RunExit::EnvironmentCall));
        assert_eq!(reg(&cpu, 1), 1);
        assert_eq!(cpu.pc(), at(3));
    }

    #[test]
    fn ebreak_stops_without_retiring() {
        let mut cpu = machine(&[addi(1, 0, 1), EBREAK]);
        assert_eq!(cpu.run(STEP_LIMIT), Ok(RunExit::Breakpoint));
        assert_eq!(cpu.pc(), at(1));
        assert_eq!(cpu.instructions_retired(), 1);
        assert_eq!(cpu.state(), ExecutionState::Stopped(StopReason::Breakpoint));
        assert_eq!(cpu.step(), Err(ExecutionError::NotRunning));
    }

    #[test]
    fn run_respects_the_step_limit() {
        // jal x0, 0: an infinite loop.
        let mut cpu = machine(&[jal(0, 0)]);
        assert_eq!(cpu.run(1000), Ok(RunExit::StepLimitReached));
        assert_eq!(cpu.instructions_retired(), 1000);
        assert_eq!(cpu.pc(), RAM_BASE);
        assert_eq!(cpu.state(), ExecutionState::Running);
        assert_eq!(cpu.run(0), Ok(RunExit::StepLimitReached));
        assert_eq!(cpu.instructions_retired(), 1000);
    }

    #[test]
    fn fence_completes_and_advances() {
        let mut cpu = machine(&[0x0FF0_000F, 0x8330_000F, ECALL]);
        assert_eq!(cpu.run(STEP_LIMIT), Ok(RunExit::EnvironmentCall));
        assert_eq!(cpu.instructions_retired(), 2);
        assert_eq!(cpu.registers().snapshot(), [0; 32]);
    }

    #[test]
    fn illegal_instruction_stops_the_cpu() {
        let mut cpu = machine(&[addi(1, 0, 1), 0xFFFF_FFFF]);
        let error = cpu.run(STEP_LIMIT).unwrap_err();
        let ExecutionError::InvalidInstruction { pc, source } = error else {
            panic!("expected an invalid-instruction error, got {error}");
        };
        assert_eq!(pc, at(1));
        assert_eq!(source.raw(), 0xFFFF_FFFF);
        assert!(matches!(source.kind(), DecodeErrorKind::Illegal(_)));
        assert_eq!(cpu.pc(), at(1));
        assert_eq!(
            cpu.state(),
            ExecutionState::Stopped(StopReason::Fault(error))
        );
        assert_eq!(error.pc(), Some(at(1)));
    }

    #[test]
    fn unsupported_instructions_are_not_no_ops() {
        // mul x3, x1, x2 must not execute as anything.
        let mut cpu = machine(&[op(AluOp::Add, 3, 1, 2) | (1 << 25), ECALL]);
        cpu.set_register(x(1), 6);
        cpu.set_register(x(2), 7);
        let error = cpu.step().unwrap_err();
        assert!(matches!(
            error,
            ExecutionError::InvalidInstruction { pc: RAM_BASE, source }
                if source.kind() == DecodeErrorKind::Unsupported(Extension::MultiplyDivide)
        ));
        assert_eq!(reg(&cpu, 3), 0);
        assert_eq!(cpu.pc(), RAM_BASE);
        assert_eq!(cpu.instructions_retired(), 0);
    }

    #[test]
    fn zeroed_memory_does_not_execute() {
        let mut cpu = machine(&[addi(1, 0, 1)]);
        assert_eq!(cpu.step(), Ok(StepOutcome::Retired));
        let error = cpu.step().unwrap_err();
        assert!(matches!(
            error,
            ExecutionError::InvalidInstruction { pc, source }
                if pc == at(1) && source.kind() == DecodeErrorKind::Illegal(IllegalEncoding::ZeroInstruction)
        ));
    }

    #[test]
    fn misaligned_pc_faults_on_fetch() {
        let mut cpu = machine(&[ECALL]);
        cpu.set_pc(RAM_BASE + 2);
        assert_eq!(
            cpu.step(),
            Err(ExecutionError::MisalignedInstructionAddress {
                pc: RAM_BASE + 2,
                target: RAM_BASE + 2
            })
        );
    }

    #[test]
    fn fetch_outside_memory_faults() {
        let end = RAM_BASE + RAM_SIZE as u64;
        let mut cpu = machine(&[]);
        cpu.set_pc(end);
        assert_eq!(
            cpu.step(),
            Err(ExecutionError::InstructionAccessFault {
                pc: end,
                source: MemoryError::OutOfBounds {
                    address: end,
                    size: 4
                },
            })
        );
        // Falling off the end of RAM sequentially also faults.
        let mut cpu = machine(&[]);
        cpu.set_pc(end - 4);
        cpu.memory_mut().write_u32(end - 4, addi(1, 0, 1)).unwrap();
        assert_eq!(cpu.step(), Ok(StepOutcome::Retired));
        assert!(
            matches!(cpu.step(), Err(ExecutionError::InstructionAccessFault { pc, .. }) if pc == end)
        );
    }

    #[test]
    fn resume_after_a_fault_retries_the_instruction() {
        let mut cpu = machine(&[load(LoadOp::Ld, 1, 10, 0), ECALL]);
        cpu.set_register(x(10), 0);
        assert!(cpu.step().is_err());
        assert_eq!(cpu.step(), Err(ExecutionError::NotRunning));
        // The host fixes the cause and resumes; the same instruction re-runs.
        cpu.set_register(x(10), DATA);
        cpu.memory_mut().write_u64(DATA, 0x1234).unwrap();
        cpu.resume();
        assert_eq!(cpu.run(STEP_LIMIT), Ok(RunExit::EnvironmentCall));
        assert_eq!(reg(&cpu, 1), 0x1234);
    }

    #[test]
    fn execution_is_deterministic() {
        let program = [
            addi(1, 0, 100),
            lui(2, 0xDEADB),
            op(AluOp::Xor, 3, 1, 2),
            store(StoreOp::Sd, 3, 10, 0),
            shift_imm(ShiftOp::Sra, 4, 3, 7),
            addi(1, 1, -1),
            branch(BranchCondition::Ne, 1, 0, -16),
            ECALL,
        ];
        let first = run(&program, &[(10, DATA)]);
        let second = run(&program, &[(10, DATA)]);
        assert_eq!(first.registers(), second.registers());
        assert_eq!(first.memory(), second.memory());
        assert_eq!(first.instructions_retired(), second.instructions_retired());
        assert_eq!(first.pc(), second.pc());
    }
}
