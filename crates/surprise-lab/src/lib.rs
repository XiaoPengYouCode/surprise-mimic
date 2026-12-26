//! Surprise Lab: `mjlab`-inspired manager-based differentiable RL environment framework.
//!
//! Core runtime building blocks ([`envs`], [`managers`], [`scene`], [`sensors`], [`terrains`],
//! [`assets`], [`runtime`], [`utils`]) with zero concrete tasks and zero RL algorithms.
//! Tasks live in `surprise-tasks` and policy optimization / runners live in `surprise-rl`.

pub mod assets;
pub mod envs;
pub mod error;
pub mod managers;
pub mod runtime;
pub mod scene;
pub mod sensors;
pub mod terrains;
pub mod utils;

pub use error::{Error, Result};
