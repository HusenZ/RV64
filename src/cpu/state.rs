//! Execution state and the results of stepping and running the CPU.

use crate::error::ExecutionError;

/// Whether the CPU is executing instructions.
///
/// Without trap handling (a later milestone), anything that would transfer
/// control to a trap handler instead stops the CPU and hands control to the
/// host. A stopped CPU refuses to step until [`Cpu::resume`] is called, so a
/// host can never accidentally execute past an unhandled `ECALL`, `EBREAK`
/// or fault.
///
/// [`Cpu::resume`]: super::Cpu::resume
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExecutionState {
    /// Ready to execute the instruction at `pc`.
    Running,
    /// Stopped; `pc` still addresses the instruction that caused the stop.
    Stopped(StopReason),
}

impl ExecutionState {
    /// Whether the CPU is ready to execute.
    pub const fn is_running(&self) -> bool {
        matches!(self, Self::Running)
    }
}

/// Why the CPU stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StopReason {
    /// An `ECALL` was executed.
    EnvironmentCall,
    /// An `EBREAK` was executed.
    Breakpoint,
    /// An instruction failed with this error.
    Fault(ExecutionError),
}

/// The result of successfully executing one instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StepOutcome {
    /// The instruction completed and `pc` now addresses the next one.
    Retired,
    /// `ECALL`: the program requests a service from the execution
    /// environment. `pc` is left on the `ECALL`, as an exception would
    /// record it, and the instruction does not count as retired; a host that
    /// services the call resumes at `pc + 4`.
    EnvironmentCall,
    /// `EBREAK`: the program requests a debugger. `pc` is left on the
    /// `EBREAK`, which does not count as retired.
    Breakpoint,
}

/// Why [`Cpu::run`](super::Cpu::run) returned without an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RunExit {
    /// The program executed `ECALL`.
    EnvironmentCall,
    /// The program executed `EBREAK`.
    Breakpoint,
    /// The step budget was used up; the CPU is still running.
    StepLimitReached,
}
