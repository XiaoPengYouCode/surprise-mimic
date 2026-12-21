//! Process-level `SIGINT` / `SIGTERM` handling mirroring Isaac Lab's `AppLauncher`
//! graceful-shutdown lifecycle.
//!
//! Installing an [`InterruptGuard`] on the main thread intercepts `SIGINT` (Ctrl+C) and `SIGTERM`
//! without adding external crates:
//! - The first signal atomically records the [`TerminationSignal`], writes a short async-signal-safe
//!   notice to `stderr`, and resets that signal's disposition to `SIG_DFL` so a second signal forces
//!   immediate termination (preventing shutdown hangs or re-entrant signal cascades).
//! - Training, probe, and evaluation loops poll [`check_interrupted`] at safe boundaries and return
//!   [`crate::Error::Interrupted`], allowing the runner to flush and mark the SwanLab run `ABORTED`
//!   before exiting with POSIX status `128 + signum` (`130` for `SIGINT`, `143` for `SIGTERM`).

use std::fmt;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Mutex, OnceLock};

#[cfg(unix)]
use std::ffi::{c_int, c_void};

/// Termination signal captured for graceful shutdown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TerminationSignal {
    /// Interactive interrupt (`Ctrl+C`, POSIX signal 2).
    SigInt,
    /// Termination request (`kill`, POSIX signal 15).
    SigTerm,
}

impl TerminationSignal {
    /// POSIX signal number (`2` for `SIGINT`, `15` for `SIGTERM`).
    #[must_use]
    pub const fn signum(self) -> i32 {
        match self {
            Self::SigInt => SIGINT,
            Self::SigTerm => SIGTERM,
        }
    }

    /// Standard POSIX exit status (`128 + signum`: `130` for `SIGINT`, `143` for `SIGTERM`).
    #[must_use]
    pub const fn exit_code(self) -> u8 {
        match self {
            Self::SigInt => 130,
            Self::SigTerm => 143,
        }
    }

    /// Canonical POSIX signal name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::SigInt => "SIGINT",
            Self::SigTerm => "SIGTERM",
        }
    }

    const fn from_signum(signum: i32) -> Option<Self> {
        match signum {
            SIGINT => Some(Self::SigInt),
            SIGTERM => Some(Self::SigTerm),
            _ => None,
        }
    }
}

impl fmt::Display for TerminationSignal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

const SIGINT: i32 = 2;
const SIGTERM: i32 = 15;

static INTERRUPTED_SIGNAL: AtomicI32 = AtomicI32::new(0);

#[cfg(unix)]
const SIG_DFL: usize = 0;
#[cfg(unix)]
const SIG_IGN: usize = 1;
#[cfg(unix)]
const SIG_ERR: usize = usize::MAX;
#[cfg(unix)]
const STDERR_FILENO: c_int = 2;

#[cfg(unix)]
unsafe extern "C" {
    fn signal(sig: c_int, handler: usize) -> usize;
    fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
}

#[cfg(unix)]
extern "C" fn handle_termination_signal(signum: c_int) {
    if INTERRUPTED_SIGNAL
        .compare_exchange(0, signum, Ordering::SeqCst, Ordering::SeqCst)
        .is_ok()
    {
        let msg: &[u8] = match signum {
            SIGINT => {
                b"\nReceived SIGINT (Ctrl+C); shutting down gracefully (press Ctrl+C again to force quit)...\n"
            }
            SIGTERM => {
                b"\nReceived SIGTERM; shutting down gracefully (send SIGTERM again to force quit)...\n"
            }
            _ => b"\nReceived termination signal; shutting down gracefully...\n",
        };
        // SAFETY: `write(2)` to `STDERR_FILENO` with a static byte buffer and `signal(2)`
        // resetting the received signal to `SIG_DFL` are both POSIX async-signal-safe.
        unsafe {
            let _ = write(STDERR_FILENO, msg.as_ptr().cast::<c_void>(), msg.len());
            let _ = signal(signum, SIG_DFL);
        }
    }
}

#[derive(Default)]
struct GuardState {
    depth: usize,
    #[cfg(unix)]
    prev_sigint: Option<usize>,
    #[cfg(unix)]
    prev_sigterm: Option<usize>,
}

fn guard_state() -> &'static Mutex<GuardState> {
    static STATE: OnceLock<Mutex<GuardState>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(GuardState::default()))
}

#[cfg(unix)]
fn install_one(sig: c_int) -> Option<usize> {
    let handler = handle_termination_signal as *const () as usize;
    // SAFETY: `handle_termination_signal` has the exact `extern "C" fn(c_int)` ABI expected by
    // POSIX `signal(2)` and only executes async-signal-safe operations.
    let prev = unsafe { signal(sig, handler) };
    if prev == SIG_ERR {
        return None;
    }
    if prev == SIG_IGN {
        // Respect explicitly ignored signals (e.g. backgrounded / `nohup` processes).
        // SAFETY: Restoring `SIG_IGN` is valid for any catchable POSIX signal.
        unsafe {
            let _ = signal(sig, SIG_IGN);
        }
        return None;
    }
    Some(prev)
}

#[cfg(unix)]
fn restore_one(sig: c_int, prev: Option<usize>) {
    if let Some(handler) = prev {
        // SAFETY: `handler` is the exact disposition returned earlier by `signal(sig, ...)`.
        unsafe {
            let _ = signal(sig, handler);
        }
    }
}

/// RAII guard keeping process-level `SIGINT` / `SIGTERM` interception active.
///
/// Guards are reference-counted so callers at both the CLI entrypoint (`xtask`) and library runner
/// (`on_policy_runner`) compose safely; OS dispositions are installed on the outermost guard and
/// restored when the last guard drops.
#[must_use = "keep the InterruptGuard alive for the duration of the interruptible scope"]
pub struct InterruptGuard {
    _private: (),
}

/// Installs graceful `SIGINT` and `SIGTERM` handling for the lifetime of the returned guard.
pub fn install() -> InterruptGuard {
    let mut state = guard_state()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if state.depth == 0 {
        INTERRUPTED_SIGNAL.store(0, Ordering::SeqCst);
        #[cfg(unix)]
        {
            state.prev_sigint = install_one(SIGINT);
            state.prev_sigterm = install_one(SIGTERM);
        }
    }
    state.depth += 1;
    InterruptGuard { _private: () }
}

impl Drop for InterruptGuard {
    fn drop(&mut self) {
        let mut state = guard_state()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.depth = state.depth.saturating_sub(1);
        if state.depth == 0 {
            #[cfg(unix)]
            {
                let prev_int = state.prev_sigint.take();
                let prev_term = state.prev_sigterm.take();
                restore_one(SIGINT, prev_int);
                restore_one(SIGTERM, prev_term);
            }
            INTERRUPTED_SIGNAL.store(0, Ordering::SeqCst);
        }
    }
}

/// Returns the first termination signal received while an [`InterruptGuard`] is active, if any.
#[must_use]
pub fn interrupted() -> Option<TerminationSignal> {
    TerminationSignal::from_signum(INTERRUPTED_SIGNAL.load(Ordering::Relaxed))
}

/// Returns `Err(Error::Interrupted { signal })` if a termination signal has been received.
pub fn check_interrupted() -> crate::Result<()> {
    if let Some(signal) = interrupted() {
        return Err(crate::Error::Interrupted { signal });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;

    #[cfg(unix)]
    unsafe extern "C" {
        fn raise(sig: c_int) -> c_int;
    }

    #[test]
    fn exit_codes_follow_posix_128_plus_signum() {
        assert_eq!(TerminationSignal::SigInt.signum(), 2);
        assert_eq!(TerminationSignal::SigInt.exit_code(), 130);
        assert_eq!(TerminationSignal::SigInt.to_string(), "SIGINT");

        assert_eq!(TerminationSignal::SigTerm.signum(), 15);
        assert_eq!(TerminationSignal::SigTerm.exit_code(), 143);
        assert_eq!(TerminationSignal::SigTerm.to_string(), "SIGTERM");
    }

    #[cfg(unix)]
    #[test]
    fn guard_captures_sigint_and_restores_state_on_drop() {
        let _outer = install();
        let _inner = install();
        assert_eq!(interrupted(), None);
        assert!(check_interrupted().is_ok());

        // SAFETY: `InterruptGuard` has installed our `SIGINT` handler for this process.
        let rc = unsafe { raise(SIGINT) };
        assert_eq!(rc, 0);
        assert_eq!(interrupted(), Some(TerminationSignal::SigInt));
        assert!(matches!(
            check_interrupted(),
            Err(Error::Interrupted {
                signal: TerminationSignal::SigInt
            })
        ));

        // Dropping the inner guard must preserve the recorded signal until the outermost drops.
        drop(_inner);
        assert_eq!(interrupted(), Some(TerminationSignal::SigInt));

        drop(_outer);
        assert_eq!(interrupted(), None);
    }
}
