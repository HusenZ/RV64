//! Whole-program tests: small hand-assembled RV64I programs that combine
//! arithmetic, memory, branches and calls, checked against results computed
//! independently in Rust.

mod common;

use common::*;
use rv64emu::decoder::{AluImmOp, AluOp, BranchCondition, LoadOp, ShiftOp, StoreOp};

// ABI register numbers, for readability.
const RA: u8 = 1;
const SP: u8 = 2;
const T0: u8 = 5;
const T1: u8 = 6;
const T2: u8 = 7;
const A0: u8 = 10;
const A1: u8 = 11;
const A2: u8 = 12;

#[test]
fn sum_of_1_to_100() {
    let program = [
        addi(A0, 0, 0),                         // a0 = 0
        addi(T0, 0, 100),                       // t0 = 100
        op(AluOp::Add, A0, A0, T0),             // loop: a0 += t0
        addi(T0, T0, -1),                       //       t0 -= 1
        branch(BranchCondition::Ne, T0, 0, -8), //       if t0 != 0 goto loop
        ECALL,
    ];
    let cpu = run(&program, &[]);
    assert_eq!(reg(&cpu, A0), 5050);
    assert_eq!(cpu.instructions_retired(), 2 + 100 * 3);
}

#[test]
fn memcpy_bytes() {
    // a0 = dst, a1 = src, a2 = len
    let program = [
        branch(BranchCondition::Eq, A2, 0, 28), // 0: if len == 0 goto done
        load(LoadOp::Lbu, T0, A1, 0),           // 1: loop: t0 = *src
        store(StoreOp::Sb, T0, A0, 0),          // 2:       *dst = t0
        addi(A0, A0, 1),                        // 3
        addi(A1, A1, 1),                        // 4
        addi(A2, A2, -1),                       // 5
        branch(BranchCondition::Ne, A2, 0, -20), // 6: if len != 0 goto loop
        ECALL,                                  // 7: done
    ];
    let source: Vec<u8> = (0..37u8).map(|i| i.wrapping_mul(29) ^ 0xA5).collect();
    let mut cpu = machine(&program);
    cpu.memory_mut().write_bytes(DATA, &source).unwrap();
    cpu.set_register(x(A0), DATA + 0x100);
    cpu.set_register(x(A1), DATA);
    cpu.set_register(x(A2), source.len() as u64);
    assert_eq!(cpu.run(STEP_LIMIT), Ok(rv64emu::RunExit::EnvironmentCall));
    assert_eq!(
        cpu.memory().read_bytes(DATA + 0x100, source.len()).unwrap(),
        &source[..]
    );
    // The byte after the copy is untouched.
    assert_eq!(
        cpu.memory()
            .read_u8(DATA + 0x100 + source.len() as u64)
            .unwrap(),
        0
    );
}

#[test]
fn fibonacci_table_in_memory() {
    // Writes fib(0..=90) as 64-bit values to a0[0..=90].
    let program = [
        addi(T0, 0, 0),                          // 0: t0 = fib(i)
        addi(T1, 0, 1),                          // 1: t1 = fib(i + 1)
        addi(A2, 0, 91),                         // 2: count
        store(StoreOp::Sd, T0, A0, 0),           // 3: loop: *a0 = t0
        op(AluOp::Add, T2, T0, T1),              // 4:       t2 = t0 + t1
        addi(T0, T1, 0),                         // 5:       t0 = t1
        addi(T1, T2, 0),                         // 6:       t1 = t2
        addi(A0, A0, 8),                         // 7:       a0 += 8
        addi(A2, A2, -1),                        // 8
        branch(BranchCondition::Ne, A2, 0, -24), // 9:       loop
        ECALL,
    ];
    let cpu = run(&program, &[(A0, DATA)]);
    let (mut a, mut b) = (0u64, 1u64);
    for i in 0..=90u64 {
        assert_eq!(cpu.memory().read_u64(DATA + 8 * i).unwrap(), a, "fib({i})");
        (a, b) = (b, a.wrapping_add(b));
    }
}

#[test]
fn recursive_factorial_with_a_stack() {
    // fact(n) = n <= 1 ? 1 : n * fact(n - 1), recursive, saving ra and n on
    // the stack. Multiplication is a shift-and-add subroutine because RV64M
    // is not available. Indices in the comments are instruction numbers.
    let program = [
        jal(RA, 12),                             // 0
        addi(0, 0, 0),                           // 1
        ECALL,                                   // 2
        addi(T0, 0, 2),                          // 3 fact
        branch(BranchCondition::Lt, A0, T0, 48), // 4
        addi(SP, SP, -16),                       // 5
        store(StoreOp::Sd, RA, SP, 8),           // 6
        store(StoreOp::Sd, A0, SP, 0),           // 7
        addi(A0, A0, -1),                        // 8
        jal(RA, -24),                            // 9
        load(LoadOp::Ld, A1, SP, 0),             // 10
        jal(RA, 28),                             // 11
        load(LoadOp::Ld, RA, SP, 8),             // 12
        addi(SP, SP, 16),                        // 13
        jalr(0, RA, 0),                          // 14
        addi(0, 0, 0),                           // 15
        addi(A0, 0, 1),                          // 16 base
        jalr(0, RA, 0),                          // 17
        addi(T1, 0, 0),                          // 18 mul
        branch(BranchCondition::Eq, A1, 0, 28),  // 19 mul loop -> 26 done
        op_imm(AluImmOp::And, T2, A1, 1),        // 20
        branch(BranchCondition::Eq, T2, 0, 8),   // 21 -> 23
        op(AluOp::Add, T1, T1, A0),              // 22
        shift_imm(ShiftOp::Sll, A0, A0, 1),      // 23 skip
        shift_imm(ShiftOp::Srl, A1, A1, 1),      // 24
        jal(0, -24),                             // 25 -> 19
        addi(A0, T1, 0),                         // 26 done
        jalr(0, RA, 0),                          // 27
    ];
    let stack_top = RAM_BASE + RAM_SIZE as u64;
    for n in 0..=20u64 {
        let cpu = run(&program, &[(A0, n), (SP, stack_top)]);
        let expected: u64 = (1..=n).product();
        assert_eq!(reg(&cpu, A0), expected, "{n}!");
        assert_eq!(reg(&cpu, SP), stack_top, "stack balanced after {n}!");
        assert_eq!(cpu.pc(), RAM_BASE + 8);
    }
}

#[test]
fn building_a_64_bit_constant() {
    // li a0, 0x1234_5678_9ABC_DEF0, expanded the way an assembler does:
    // each ADDI immediate is sign-extended, so the preceding parts are
    // rounded up to compensate.
    let program = [
        lui(A0, 0x1234),                     // 0x0000_0000_0123_4000
        addiw(A0, A0, 0x568),                // 0x0000_0000_0123_4568
        shift_imm(ShiftOp::Sll, A0, A0, 12), // 0x0000_0012_3456_8000
        addi(A0, A0, -1893),                 // 0x0000_0012_3456_789B
        shift_imm(ShiftOp::Sll, A0, A0, 12), // 0x0001_2345_6789_B000
        addi(A0, A0, -1074),                 // 0x0001_2345_6789_ABCE
        shift_imm(ShiftOp::Sll, A0, A0, 12), // 0x1234_5678_9ABC_E000
        addi(A0, A0, -272),                  // 0x1234_5678_9ABC_DEF0
        ECALL,
    ];
    let cpu = run(&program, &[]);
    assert_eq!(reg(&cpu, A0), 0x1234_5678_9ABC_DEF0);
}

#[test]
fn bubble_sort_of_signed_words() {
    // Sorts a1 signed 64-bit values at a0 in place (signed comparisons).
    const A3: u8 = 13;
    let program = [
        addi(T0, A1, -1),                        // 0
        branch(BranchCondition::Ge, 0, T0, 48),  // 1 -> 13
        addi(T1, A0, 0),                         // 2
        addi(T2, T0, 0),                         // 3
        load(LoadOp::Ld, A2, T1, 0),             // 4 inner
        load(LoadOp::Ld, A3, T1, 8),             // 5
        branch(BranchCondition::Ge, A3, A2, 12), // 6 -> 9
        store(StoreOp::Sd, A3, T1, 0),           // 7
        store(StoreOp::Sd, A2, T1, 8),           // 8
        addi(T1, T1, 8),                         // 9 noswap
        addi(T2, T2, -1),                        // 10
        branch(BranchCondition::Ne, T2, 0, -28), // 11 -> 4
        jal(0, 8),                               // 12 -> 14
        ECALL,                                   // 13 done
        addi(T0, T0, -1),                        // 14
        jal(0, -56),                             // 15 -> 1
    ];
    let mut values: Vec<i64> = vec![5, -3, i64::MAX, 0, i64::MIN, 42, -1, 7, 7, -100];
    let mut cpu = machine(&program);
    for (i, value) in values.iter().enumerate() {
        cpu.memory_mut()
            .write_u64(DATA + 8 * i as u64, *value as u64)
            .unwrap();
    }
    cpu.set_register(x(A0), DATA);
    cpu.set_register(x(A1), values.len() as u64);
    assert_eq!(cpu.run(STEP_LIMIT), Ok(rv64emu::RunExit::EnvironmentCall));
    values.sort_unstable();
    for (i, value) in values.iter().enumerate() {
        assert_eq!(
            cpu.memory().read_u64(DATA + 8 * i as u64).unwrap() as i64,
            *value,
            "index {i}"
        );
    }
}
