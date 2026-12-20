//! Shared test support: an independent instruction encoder and a program
//! harness.
//!
//! The encoder scatters immediate bits with its own code, written from the
//! specification's format figures, rather than reusing the decoder, so
//! encode/decode round trips genuinely cross-check the decoder.

// Each integration-test crate uses a different subset of these helpers.
#![allow(dead_code)]

use rv64emu::decoder::{
    AluImmOp, AluOp, BranchCondition, FenceMode, Instruction, LoadOp, ShiftOp, StoreOp, WordOp,
};
use rv64emu::{Cpu, Memory, Register, RunExit};

/// Major opcodes, from the base opcode map.
pub mod opcode {
    pub const LOAD: u32 = 0b000_0011;
    pub const MISC_MEM: u32 = 0b000_1111;
    pub const OP_IMM: u32 = 0b001_0011;
    pub const AUIPC: u32 = 0b001_0111;
    pub const OP_IMM_32: u32 = 0b001_1011;
    pub const STORE: u32 = 0b010_0011;
    pub const OP: u32 = 0b011_0011;
    pub const LUI: u32 = 0b011_0111;
    pub const OP_32: u32 = 0b011_1011;
    pub const BRANCH: u32 = 0b110_0011;
    pub const JALR: u32 = 0b110_0111;
    pub const JAL: u32 = 0b110_1111;
    pub const SYSTEM: u32 = 0b111_0011;
}

pub const ECALL: u32 = 0x0000_0073;
pub const EBREAK: u32 = 0x0010_0073;

/// Register `x{index}`.
pub fn x(index: u8) -> Register {
    Register::new(index).expect("register index must be below 32")
}

fn r(register: Register) -> u32 {
    u32::from(register.index())
}

pub fn r_type(
    opcode: u32,
    rd: Register,
    funct3: u32,
    rs1: Register,
    rs2: Register,
    funct7: u32,
) -> u32 {
    (funct7 << 25) | (r(rs2) << 20) | (r(rs1) << 15) | (funct3 << 12) | (r(rd) << 7) | opcode
}

pub fn i_type(opcode: u32, rd: Register, funct3: u32, rs1: Register, imm: i32) -> u32 {
    assert!(
        (-2048..=2047).contains(&imm),
        "I-immediate {imm} out of range"
    );
    let imm = imm as u32 & 0xFFF;
    (imm << 20) | (r(rs1) << 15) | (funct3 << 12) | (r(rd) << 7) | opcode
}

pub fn s_type(opcode: u32, funct3: u32, rs1: Register, rs2: Register, imm: i32) -> u32 {
    assert!(
        (-2048..=2047).contains(&imm),
        "S-immediate {imm} out of range"
    );
    let imm = imm as u32 & 0xFFF;
    ((imm >> 5) << 25)
        | (r(rs2) << 20)
        | (r(rs1) << 15)
        | (funct3 << 12)
        | ((imm & 0x1F) << 7)
        | opcode
}

pub fn b_type(opcode: u32, funct3: u32, rs1: Register, rs2: Register, offset: i32) -> u32 {
    assert!(offset % 2 == 0, "B-offset {offset} must be even");
    assert!(
        (-4096..=4094).contains(&offset),
        "B-offset {offset} out of range"
    );
    let imm = offset as u32;
    (((imm >> 12) & 0x1) << 31)
        | (((imm >> 5) & 0x3F) << 25)
        | (r(rs2) << 20)
        | (r(rs1) << 15)
        | (funct3 << 12)
        | (((imm >> 1) & 0xF) << 8)
        | (((imm >> 11) & 0x1) << 7)
        | opcode
}

pub fn u_type(opcode: u32, rd: Register, imm: i32) -> u32 {
    assert!(imm & 0xFFF == 0, "U-immediate {imm:#x} has low bits set");
    (imm as u32) | (r(rd) << 7) | opcode
}

pub fn j_type(opcode: u32, rd: Register, offset: i32) -> u32 {
    assert!(offset % 2 == 0, "J-offset {offset} must be even");
    assert!(
        (-1_048_576..=1_048_574).contains(&offset),
        "J-offset {offset} out of range"
    );
    let imm = offset as u32;
    (((imm >> 20) & 0x1) << 31)
        | (((imm >> 1) & 0x3FF) << 21)
        | (((imm >> 11) & 0x1) << 20)
        | (((imm >> 12) & 0xFF) << 12)
        | (r(rd) << 7)
        | opcode
}

/// Encodes an instruction. `FENCE` is encoded with `rd = rs1 = 0`.
pub fn encode(instruction: &Instruction) -> u32 {
    use opcode::*;
    match *instruction {
        Instruction::Op { op, rd, rs1, rs2 } => {
            let (funct7, funct3) = match op {
                AluOp::Add => (0b000_0000, 0b000),
                AluOp::Sub => (0b010_0000, 0b000),
                AluOp::Sll => (0b000_0000, 0b001),
                AluOp::Slt => (0b000_0000, 0b010),
                AluOp::Sltu => (0b000_0000, 0b011),
                AluOp::Xor => (0b000_0000, 0b100),
                AluOp::Srl => (0b000_0000, 0b101),
                AluOp::Sra => (0b010_0000, 0b101),
                AluOp::Or => (0b000_0000, 0b110),
                AluOp::And => (0b000_0000, 0b111),
            };
            r_type(OP, rd, funct3, rs1, rs2, funct7)
        }
        Instruction::OpImm { op, rd, rs1, imm } => {
            let funct3 = match op {
                AluImmOp::Add => 0b000,
                AluImmOp::Slt => 0b010,
                AluImmOp::Sltu => 0b011,
                AluImmOp::Xor => 0b100,
                AluImmOp::Or => 0b110,
                AluImmOp::And => 0b111,
            };
            i_type(OP_IMM, rd, funct3, rs1, imm)
        }
        Instruction::ShiftImm { op, rd, rs1, shamt } => {
            assert!(shamt < 64, "shamt {shamt} out of range");
            let (funct6, funct3) = match op {
                ShiftOp::Sll => (0b00_0000, 0b001),
                ShiftOp::Srl => (0b00_0000, 0b101),
                ShiftOp::Sra => (0b01_0000, 0b101),
            };
            (funct6 << 26)
                | (u32::from(shamt) << 20)
                | (r(rs1) << 15)
                | (funct3 << 12)
                | (r(rd) << 7)
                | OP_IMM
        }
        Instruction::OpWord { op, rd, rs1, rs2 } => {
            let (funct7, funct3) = match op {
                WordOp::Add => (0b000_0000, 0b000),
                WordOp::Sub => (0b010_0000, 0b000),
                WordOp::Sll => (0b000_0000, 0b001),
                WordOp::Srl => (0b000_0000, 0b101),
                WordOp::Sra => (0b010_0000, 0b101),
            };
            r_type(OP_32, rd, funct3, rs1, rs2, funct7)
        }
        Instruction::AddImmWord { rd, rs1, imm } => i_type(OP_IMM_32, rd, 0b000, rs1, imm),
        Instruction::ShiftImmWord { op, rd, rs1, shamt } => {
            assert!(shamt < 32, "shamt {shamt} out of range");
            let (funct7, funct3) = match op {
                ShiftOp::Sll => (0b000_0000, 0b001),
                ShiftOp::Srl => (0b000_0000, 0b101),
                ShiftOp::Sra => (0b010_0000, 0b101),
            };
            (funct7 << 25)
                | (u32::from(shamt) << 20)
                | (r(rs1) << 15)
                | (funct3 << 12)
                | (r(rd) << 7)
                | OP_IMM_32
        }
        Instruction::Lui { rd, imm } => u_type(LUI, rd, imm),
        Instruction::Auipc { rd, imm } => u_type(AUIPC, rd, imm),
        Instruction::Jal { rd, offset } => j_type(JAL, rd, offset),
        Instruction::Jalr { rd, rs1, offset } => i_type(JALR, rd, 0b000, rs1, offset),
        Instruction::Branch {
            cond,
            rs1,
            rs2,
            offset,
        } => {
            let funct3 = match cond {
                BranchCondition::Eq => 0b000,
                BranchCondition::Ne => 0b001,
                BranchCondition::Lt => 0b100,
                BranchCondition::Ge => 0b101,
                BranchCondition::Ltu => 0b110,
                BranchCondition::Geu => 0b111,
            };
            b_type(BRANCH, funct3, rs1, rs2, offset)
        }
        Instruction::Load {
            op,
            rd,
            rs1,
            offset,
        } => {
            let funct3 = match op {
                LoadOp::Lb => 0b000,
                LoadOp::Lh => 0b001,
                LoadOp::Lw => 0b010,
                LoadOp::Ld => 0b011,
                LoadOp::Lbu => 0b100,
                LoadOp::Lhu => 0b101,
                LoadOp::Lwu => 0b110,
            };
            i_type(LOAD, rd, funct3, rs1, offset)
        }
        Instruction::Store {
            op,
            rs1,
            rs2,
            offset,
        } => {
            let funct3 = match op {
                StoreOp::Sb => 0b000,
                StoreOp::Sh => 0b001,
                StoreOp::Sw => 0b010,
                StoreOp::Sd => 0b011,
            };
            s_type(STORE, funct3, rs1, rs2, offset)
        }
        Instruction::Fence { mode, pred, succ } => {
            let fm = match mode {
                FenceMode::Normal => 0b0000,
                FenceMode::Tso => 0b1000,
            };
            (fm << 28) | (u32::from(pred.bits()) << 24) | (u32::from(succ.bits()) << 20) | MISC_MEM
        }
        Instruction::Ecall => ECALL,
        Instruction::Ebreak => EBREAK,
    }
}

// ---- Assembler-style builders (register numbers as plain integers) ----

pub fn op(op: AluOp, rd: u8, rs1: u8, rs2: u8) -> u32 {
    encode(&Instruction::Op {
        op,
        rd: x(rd),
        rs1: x(rs1),
        rs2: x(rs2),
    })
}

pub fn op_imm(op: AluImmOp, rd: u8, rs1: u8, imm: i32) -> u32 {
    encode(&Instruction::OpImm {
        op,
        rd: x(rd),
        rs1: x(rs1),
        imm,
    })
}

pub fn addi(rd: u8, rs1: u8, imm: i32) -> u32 {
    op_imm(AluImmOp::Add, rd, rs1, imm)
}

pub fn shift_imm(op: ShiftOp, rd: u8, rs1: u8, shamt: u8) -> u32 {
    encode(&Instruction::ShiftImm {
        op,
        rd: x(rd),
        rs1: x(rs1),
        shamt,
    })
}

pub fn op_word(op: WordOp, rd: u8, rs1: u8, rs2: u8) -> u32 {
    encode(&Instruction::OpWord {
        op,
        rd: x(rd),
        rs1: x(rs1),
        rs2: x(rs2),
    })
}

pub fn addiw(rd: u8, rs1: u8, imm: i32) -> u32 {
    encode(&Instruction::AddImmWord {
        rd: x(rd),
        rs1: x(rs1),
        imm,
    })
}

pub fn shift_imm_word(op: ShiftOp, rd: u8, rs1: u8, shamt: u8) -> u32 {
    encode(&Instruction::ShiftImmWord {
        op,
        rd: x(rd),
        rs1: x(rs1),
        shamt,
    })
}

/// `lui rd, upper` where `upper` is the 20-bit field value.
pub fn lui(rd: u8, upper: u32) -> u32 {
    assert!(upper < (1 << 20));
    encode(&Instruction::Lui {
        rd: x(rd),
        imm: (upper << 12) as i32,
    })
}

/// `auipc rd, upper` where `upper` is the 20-bit field value.
pub fn auipc(rd: u8, upper: u32) -> u32 {
    assert!(upper < (1 << 20));
    encode(&Instruction::Auipc {
        rd: x(rd),
        imm: (upper << 12) as i32,
    })
}

pub fn jal(rd: u8, offset: i32) -> u32 {
    encode(&Instruction::Jal { rd: x(rd), offset })
}

pub fn jalr(rd: u8, rs1: u8, offset: i32) -> u32 {
    encode(&Instruction::Jalr {
        rd: x(rd),
        rs1: x(rs1),
        offset,
    })
}

pub fn branch(cond: BranchCondition, rs1: u8, rs2: u8, offset: i32) -> u32 {
    encode(&Instruction::Branch {
        cond,
        rs1: x(rs1),
        rs2: x(rs2),
        offset,
    })
}

pub fn load(op: LoadOp, rd: u8, rs1: u8, offset: i32) -> u32 {
    encode(&Instruction::Load {
        op,
        rd: x(rd),
        rs1: x(rs1),
        offset,
    })
}

pub fn store(op: StoreOp, rs2: u8, rs1: u8, offset: i32) -> u32 {
    encode(&Instruction::Store {
        op,
        rs1: x(rs1),
        rs2: x(rs2),
        offset,
    })
}

// ---- Program harness ----

/// Where test programs are loaded and start executing.
pub const RAM_BASE: u64 = 0x8000_0000;
/// Size of the test RAM region.
pub const RAM_SIZE: usize = 0x1_0000;
/// A scratch data area inside RAM, well away from the code.
pub const DATA: u64 = RAM_BASE + 0x8000;
/// Step budget for test programs; every test program finishes far sooner.
pub const STEP_LIMIT: u64 = 100_000;

/// A CPU with `program` loaded at [`RAM_BASE`] and `pc` pointing at it.
pub fn machine(program: &[u32]) -> Cpu {
    let mut memory = Memory::new(RAM_BASE, RAM_SIZE).expect("valid RAM region");
    let bytes: Vec<u8> = program.iter().flat_map(|word| word.to_le_bytes()).collect();
    memory
        .write_bytes(RAM_BASE, &bytes)
        .expect("program fits in RAM");
    Cpu::new(memory, RAM_BASE)
}

/// Runs `program` with the given initial registers until it reaches an
/// `ECALL`, asserting that it does.
pub fn run(program: &[u32], initial: &[(u8, u64)]) -> Cpu {
    let mut cpu = machine(program);
    for &(register, value) in initial {
        cpu.set_register(x(register), value);
    }
    assert_eq!(cpu.run(STEP_LIMIT), Ok(RunExit::EnvironmentCall));
    cpu
}

/// Reads `x{index}`.
pub fn reg(cpu: &Cpu, index: u8) -> u64 {
    cpu.register(x(index))
}
