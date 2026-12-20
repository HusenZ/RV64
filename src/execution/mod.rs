//! M2: RV64I instruction semantics.
//!
//! [`execute`] dispatches a decoded [`Instruction`](crate::decoder::Instruction)
//! to a small handler per instruction family. Handlers read their operands,
//! perform every check that can fail, and only then write their single
//! architectural result (a register or a memory location). This ordering is
//! what makes every [`ExecutionError`](crate::ExecutionError) precise.
//!
//! Program-counter updates are not performed here: handlers return a
//! [`Control`] and the CPU applies it, so PC sequencing lives in one place.

mod arithmetic;
mod branches;
mod execute;
mod loads_stores;

pub(crate) use execute::{Control, execute};
