//! The hart: architectural state plus the fetch–decode–execute loop.

mod registers;
mod state;

pub use registers::{REGISTER_COUNT, Register, RegisterFile};
pub use state::{ExecutionState, RunExit, StepOutcome, StopReason};

use crate::decoder::{self, INSTRUCTION_BYTES};
use crate::error::ExecutionError;
use crate::execution::{self, Control};
use crate::memory::Memory;

/// Required alignment of instruction addresses, in bytes (IALIGN = 32).
/// This would drop to 2 if the C extension were implemented.
pub const INSTRUCTION_ALIGNMENT: u64 = 4;

/// A single RV64I hart with its own memory.
///
/// Execution is fully deterministic: the same memory image, register
/// contents and program counter always produce the same sequence of states.
#[derive(Clone, Debug)]
pub struct Cpu {
    registers: RegisterFile,
    pc: u64,
    memory: Memory,
    state: ExecutionState,
    retired: u64,
}

impl Cpu {
    /// Creates a running CPU with all registers zero and `pc = reset_pc`.
    pub const fn new(memory: Memory, reset_pc: u64) -> Self {
        Self {
            registers: RegisterFile::new(),
            pc: reset_pc,
            memory,
            state: ExecutionState::Running,
            retired: 0,
        }
    }

    /// The program counter.
    pub const fn pc(&self) -> u64 {
        self.pc
    }

    /// Sets the program counter. Alignment is checked when the next
    /// instruction is fetched.
    pub const fn set_pc(&mut self, pc: u64) {
        self.pc = pc;
    }

    /// Reads an integer register.
    pub const fn register(&self, register: Register) -> u64 {
        self.registers.read(register)
    }

    /// Writes an integer register; writes to `x0` are discarded.
    pub const fn set_register(&mut self, register: Register, value: u64) {
        self.registers.write(register, value);
    }

    /// The integer register file.
    pub const fn registers(&self) -> &RegisterFile {
        &self.registers
    }

    /// The memory.
    pub const fn memory(&self) -> &Memory {
        &self.memory
    }

    /// The memory, mutably (for loading programs and inspecting results).
    pub const fn memory_mut(&mut self) -> &mut Memory {
        &mut self.memory
    }

    /// The execution state.
    pub const fn state(&self) -> ExecutionState {
        self.state
    }

    /// Returns a stopped CPU to [`ExecutionState::Running`] without touching
    /// any other state. To continue after a serviced `ECALL`, advance `pc`
    /// past it with [`set_pc`](Self::set_pc) first.
    pub const fn resume(&mut self) {
        self.state = ExecutionState::Running;
    }

    /// Number of instructions retired since creation. `ECALL`, `EBREAK` and
    /// failed instructions do not retire.
    pub const fn instructions_retired(&self) -> u64 {
        self.retired
    }

    /// Fetches, decodes and executes one instruction.
    ///
    /// On success the outcome says whether the instruction retired or
    /// stopped the CPU (`ECALL`/`EBREAK`). On failure the CPU is stopped
    /// with [`StopReason::Fault`] and its architectural state is exactly as
    /// it was before the step.
    ///
    /// # Errors
    ///
    /// [`ExecutionError::NotRunning`] if the CPU is stopped (the state is
    /// left unchanged); otherwise the error that stopped the instruction.
    pub fn step(&mut self) -> Result<StepOutcome, ExecutionError> {
        if !self.state.is_running() {
            return Err(ExecutionError::NotRunning);
        }
        let result = self.execute_next();
        self.state = match result {
            Ok(StepOutcome::Retired) => ExecutionState::Running,
            Ok(StepOutcome::EnvironmentCall) => {
                ExecutionState::Stopped(StopReason::EnvironmentCall)
            }
            Ok(StepOutcome::Breakpoint) => ExecutionState::Stopped(StopReason::Breakpoint),
            Err(error) => ExecutionState::Stopped(StopReason::Fault(error)),
        };
        result
    }

    /// Steps until the program executes `ECALL` or `EBREAK`, an instruction
    /// fails, or `max_steps` instructions have been attempted.
    ///
    /// The step bound keeps runaway programs from hanging the host.
    ///
    /// # Errors
    ///
    /// The first error returned by [`step`](Self::step).
    pub fn run(&mut self, max_steps: u64) -> Result<RunExit, ExecutionError> {
        for _ in 0..max_steps {
            match self.step()? {
                StepOutcome::Retired => {}
                StepOutcome::EnvironmentCall => return Ok(RunExit::EnvironmentCall),
                StepOutcome::Breakpoint => return Ok(RunExit::Breakpoint),
            }
        }
        Ok(RunExit::StepLimitReached)
    }

    fn execute_next(&mut self) -> Result<StepOutcome, ExecutionError> {
        let pc = self.pc;
        let raw = self.fetch(pc)?;
        let decoded = decoder::decode(raw)
            .map_err(|source| ExecutionError::InvalidInstruction { pc, source })?;
        let control = execution::execute(
            decoded.instruction(),
            pc,
            &mut self.registers,
            &mut self.memory,
        )?;
        let next_pc = match control {
            Control::Next => pc.wrapping_add(INSTRUCTION_BYTES),
            Control::Jump(target) => target,
            Control::EnvironmentCall => return Ok(StepOutcome::EnvironmentCall),
            Control::Breakpoint => return Ok(StepOutcome::Breakpoint),
        };
        self.pc = next_pc;
        self.retired = self.retired.wrapping_add(1);
        Ok(StepOutcome::Retired)
    }

    fn fetch(&self, pc: u64) -> Result<u32, ExecutionError> {
        if !pc.is_multiple_of(INSTRUCTION_ALIGNMENT) {
            return Err(ExecutionError::MisalignedInstructionAddress { pc, target: pc });
        }
        self.memory
            .read_u32(pc)
            .map_err(|source| ExecutionError::InstructionAccessFault { pc, source })
    }
}
