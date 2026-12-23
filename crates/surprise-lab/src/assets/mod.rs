//! Robot asset descriptions ([`RobotSpec`]) and compiled kinematic models ([`Model`]).

pub mod model;
pub mod robot;

pub use model::{BODY_NAMES, Body, JOINTS, Link, Model, quat, wxyz};
pub use robot::{
    ClearanceBox, FootCapsule, G1_FEET, G1_JOINTS, G1_LINKS, G1_TRACKED_BODIES, ModelCamera,
    RobotSpec,
};
