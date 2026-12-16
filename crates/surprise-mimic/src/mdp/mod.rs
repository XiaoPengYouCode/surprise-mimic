//! Motion-tracking MDP term plugin library (`commands`, `observations`, `rewards`,
//! `terminations`) registered into `surprise_lab::managers::TermRegistry`.

pub mod commands;
pub mod observations;
pub mod rewards;
pub mod terminations;

use std::sync::Once;

static TERMS_INIT: Once = Once::new();

/// Registers all `"mimic::*"` command, observation, reward, and termination factories with
/// [`surprise_lab::managers::TermRegistry`]. Idempotent and thread-safe.
pub fn register_terms() {
    TERMS_INIT.call_once(|| {
        commands::register_terms();
        observations::register_terms();
        rewards::register_terms();
        terminations::register_terms();
    });
}
