//! Compiled runtime event manager (`EventManager`) driven by [`crate::envs::EventManagerCfg`].
//!
//! Mirrors Isaac Lab's `EventManager` lifecycle:
//! - [`crate::envs::EventMode::Startup`]: one-time environment initialization DR (`friction`, `com`,
//!   `encoder_bias`, `physics`), preserved across partial episode resets.
//! - [`crate::envs::EventMode::Reset`]: per-episode reset perturbations and DR, plus optional
//!   `preserve_on_play` eval-mode resets (e.g. tilted initial poses for `StandUp`).
//! - [`crate::envs::EventMode::Interval`]: stochastic in-episode perturbations such as root velocity
//!   impulses (`PushRobot`) with physical pose/height gating.

use crate::envs::{
    EventManagerCfg, Mode, PhysicsDr, PhysicsRandomizationParams, PushEventSpec, PushGate,
    ResetRandomizationParams, StartupRandomizationParams,
};
use crate::utils::PhysicsDrBatch;
use crate::utils::geometry::{cat, gravity, part, unit_root};
use crate::{Error, Result};
use burn::tensor::{Bool, Device, Tensor, TensorData};
use surprise_random::{Key, Keys};

/// Compiled runtime event manager executing `Startup`, `Reset`, `Eval`, and `Interval` events.
#[derive(Clone, Debug)]
pub struct EventManager {
    startup: StartupRandomizationParams,
    reset: ResetRandomizationParams,
    eval_reset: Option<ResetRandomizationParams>,
    interval_pushes: Vec<PushEventSpec>,
}

impl EventManager {
    /// Validates `cfg` and compiles startup, reset, eval-reset, and interval event specs.
    pub fn compile(cfg: &EventManagerCfg) -> Result<Self> {
        cfg.validate()?;
        Ok(Self {
            startup: cfg.startup_params(),
            reset: cfg.reset_params(),
            eval_reset: cfg.eval_reset_params(),
            interval_pushes: cfg.interval_pushes(),
        })
    }

    #[must_use]
    pub fn startup_params(&self) -> &StartupRandomizationParams {
        &self.startup
    }

    #[must_use]
    pub fn reset_params(&self) -> &ResetRandomizationParams {
        &self.reset
    }

    #[must_use]
    pub fn eval_reset_params(&self) -> Option<&ResetRandomizationParams> {
        self.eval_reset.as_ref()
    }

    #[must_use]
    pub fn interval_pushes(&self) -> &[PushEventSpec] {
        &self.interval_pushes
    }

    #[must_use]
    pub fn has_startup_dr(&self) -> bool {
        self.startup.is_active()
    }

    /// Samples startup (or fallback reset-mode) per-world physical DR multipliers `[N, 6]`
    /// during environment initialization or full reset. Returns `Ok(None)` in `Mode::Eval`
    /// or when no physical DR is active.
    pub fn sample_startup_physics_dr(
        &self,
        num_envs: usize,
        mode: Mode,
        dr_scale: f32,
        key: Key,
        device: &Device,
    ) -> Result<Option<PhysicsDr>> {
        let physics = self.startup.physics.unwrap_or(self.reset.physics);
        Self::sample_physics_dr(&physics, num_envs, mode, dr_scale, key, device)
    }

    /// Samples reset-mode per-world physical DR multipliers `[N, 6]` for partial episode resets.
    /// Returns `Ok(None)` in `Mode::Eval`, when startup physics DR owns the parameters, or when
    /// reset physics DR is inactive.
    pub fn sample_reset_physics_dr(
        &self,
        num_envs: usize,
        mode: Mode,
        dr_scale: f32,
        key: Key,
        device: &Device,
    ) -> Result<Option<PhysicsDr>> {
        if self.startup.physics.is_some() {
            return Ok(None);
        }
        Self::sample_physics_dr(&self.reset.physics, num_envs, mode, dr_scale, key, device)
    }

    fn sample_physics_dr(
        physics: &PhysicsRandomizationParams,
        num_envs: usize,
        mode: Mode,
        dr_scale: f32,
        key: Key,
        device: &Device,
    ) -> Result<Option<PhysicsDr>> {
        if mode != Mode::Train || !physics.is_active() {
            return Ok(None);
        }
        if num_envs == 0 {
            return Err(Error::InvalidConfig {
                field: "events.num_envs",
                reason: "sample_physics_dr requires num_envs >= 1".into(),
            });
        }
        let keys = Keys::root(key, device).split(num_envs)?;
        let batch = PhysicsDrBatch::sample(&keys, physics, dr_scale, device)?;
        Ok(Some(PhysicsDr {
            params: batch.params,
        }))
    }

    /// Applies configured `EventMode::Interval` root velocity pushes to `qvel`, respecting
    /// the `done` mask and any [`PushGate::UprightGrounded`] pose/height bounds.
    ///
    /// Pass `rel_z = Some(&height_above_terrain)` on rough terrain; pass `None` on flat ground
    /// (`z = 0`) to use `qpos[:, 2]` directly.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_interval_pushes(
        &self,
        qvel: &Tensor<2>,
        qpos: &Tensor<2>,
        done: &Tensor<1, Bool>,
        rel_z: Option<&Tensor<1>>,
        height_scale: f32,
        key: Key,
        device: &Device,
    ) -> Result<Tensor<2>> {
        if self.interval_pushes.is_empty() {
            return Ok(qvel.clone());
        }
        let [n, nv] = qvel.dims();
        let [qn, nq] = qpos.dims();
        let [dn] = done.dims();
        if n == 0 || qn != n || dn != n {
            return Err(Error::ShapeMismatch {
                context: "EventManager::apply_interval_pushes batch size",
                expected: format!("matching batch size >= 1 (qvel={n})"),
                actual: format!("qvel={n}, qpos={qn}, done={dn}"),
            });
        }
        if nv < 6 || nq < 7 {
            return Err(Error::ShapeMismatch {
                context: "EventManager::apply_interval_pushes state width",
                expected: "qpos >= 7 and qvel >= 6".into(),
                actual: format!("(nq={nq}, nv={nv})"),
            });
        }
        if let Some(rz) = rel_z
            && rz.dims() != [n]
        {
            return Err(Error::ShapeMismatch {
                context: "EventManager::apply_interval_pushes rel_z",
                expected: format!("[{n}]"),
                actual: format!("{:?}", rz.dims()),
            });
        }

        let mut next_qvel = qvel.clone();
        let not_done = done.clone().bool_not();
        let keys = Keys::root(key.child(97), device).split(n)?;
        let s = height_scale;
        let s_sqrt = height_scale.sqrt();

        for (idx, push) in self.interval_pushes.iter().enumerate() {
            let push_keys = keys.child(u32::try_from(idx)?)?;
            let mut active = push_keys
                .child(0)?
                .uniform(1)?
                .squeeze_dim::<1>(1)
                .lower_elem(f64::from(push.prob_per_step))
                .bool_and(not_done.clone());
            match push.gate {
                PushGate::Always => {}
                PushGate::UprightGrounded {
                    min_up_z,
                    min_z,
                    max_z,
                } => {
                    let up_z = -part(&gravity(&unit_root(qpos)), 2, 1).squeeze_dim::<1>(1);
                    let height = match rel_z {
                        Some(z) => z.clone(),
                        None => part(qpos, 2, 1).squeeze_dim::<1>(1),
                    };
                    let gate = up_z
                        .greater_elem(f64::from(min_up_z))
                        .bool_and(height.clone().greater_elem(f64::from(min_z)))
                        .bool_and(height.lower_elem(f64::from(max_z)));
                    active = active.bool_and(gate);
                }
            }
            let lim = Tensor::from_data(
                TensorData::new(
                    vec![
                        push.lin_vel[0] * s,
                        push.lin_vel[1] * s,
                        push.lin_vel[2] * s,
                        push.ang_vel[0] * s_sqrt,
                        push.ang_vel[1] * s_sqrt,
                        push.ang_vel[2] * s_sqrt,
                    ],
                    [1, 6],
                ),
                device,
            );
            let impulse = (push_keys.child(1)?.uniform(6)? * 2.0 - 1.0) * lim;
            let mask = active.unsqueeze_dim::<2>(1).expand([n, 6]);
            let delta_root = impulse.mask_fill(mask.bool_not(), 0.0);
            let new_root = part(&next_qvel, 0, 6) + delta_root;
            next_qvel = if nv > 6 {
                cat(vec![new_root, part(&next_qvel, 6, nv - 6)])
            } else {
                new_root
            };
        }
        Ok(next_qvel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envs::{EventMode, EventTerm, EventTermCfg};

    fn floats<const D: usize>(t: Tensor<D>) -> Result<Vec<f32>> {
        Ok(t.try_into_data()?.try_into_vec_as::<f32>()?)
    }

    #[test]
    fn event_manager_dispatches_startup_reset_eval_preserve_and_interval() -> Result<()> {
        let device = Device::flex();
        let cfg = EventManagerCfg {
            terms: vec![
                EventTermCfg {
                    name: "startup_friction".into(),
                    mode: EventMode::Startup,
                    term: EventTerm::RandomizeFriction { min: 0.4, max: 1.2 },
                    preserve_on_play: false,
                },
                EventTermCfg {
                    name: "startup_physics".into(),
                    mode: EventMode::Startup,
                    term: EventTerm::RandomizePhysics {
                        mass_scale: [0.85, 1.15],
                        kp_scale: [0.9, 1.1],
                        kv_scale: [0.9, 1.1],
                        motor_strength_scale: [0.9, 1.1],
                        joint_friction_scale: [0.8, 1.2],
                        restitution_range: [0.0, 0.1],
                    },
                    preserve_on_play: false,
                },
                EventTermCfg {
                    name: "reset_pose".into(),
                    mode: EventMode::Reset,
                    term: EventTerm::ResetPoseNoise {
                        pos: [0.05, 0.05, 0.02],
                        rot_axis: [0.4, 0.4, 0.2],
                        joints: 0.0,
                    },
                    preserve_on_play: true,
                },
                EventTermCfg {
                    name: "reset_com".into(),
                    mode: EventMode::Reset,
                    term: EventTerm::RandomizeComOffset {
                        range: [0.03, 0.03, 0.03],
                    },
                    preserve_on_play: false,
                },
                EventTermCfg {
                    name: "push_upright".into(),
                    mode: EventMode::Interval { prob_per_step: 1.0 },
                    term: EventTerm::PushRobot {
                        lin_vel: [0.5, 0.5, 0.1],
                        ang_vel: [0.3, 0.3, 0.2],
                        gate: PushGate::UprightGrounded {
                            min_up_z: 0.85,
                            min_z: 0.5,
                            max_z: 1.0,
                        },
                    },
                    preserve_on_play: false,
                },
            ],
        };

        let em = EventManager::compile(&cfg)?;
        assert!(em.has_startup_dr());
        assert_eq!(em.startup_params().friction, Some((0.4, 1.2)));
        assert!(em.startup_params().physics.is_some());
        assert_eq!(em.reset_params().pos, [0.05, 0.05, 0.02]);
        assert_eq!(em.reset_params().com, [0.03, 0.03, 0.03]);
        assert_eq!(em.interval_pushes().len(), 1);

        // Eval reset params must include ONLY `preserve_on_play: true` terms (pose noise, not com).
        let eval_params = em
            .eval_reset_params()
            .ok_or_else(|| Error::Invalid("expected eval_reset_params".into()))?;
        assert_eq!(eval_params.pos, [0.05, 0.05, 0.02]);
        assert_eq!(eval_params.rot_axis, [0.4, 0.4, 0.2]);
        assert_eq!(eval_params.com, [0.0, 0.0, 0.0]);

        // Startup physics DR samples in Train, returns None in Eval, and suppresses reset physics DR.
        assert!(
            em.sample_startup_physics_dr(4, Mode::Train, 1.0, Key::seed(1), &device)?
                .is_some()
        );
        assert!(
            em.sample_startup_physics_dr(4, Mode::Eval, 1.0, Key::seed(1), &device)?
                .is_none()
        );
        assert!(
            em.sample_reset_physics_dr(4, Mode::Train, 1.0, Key::seed(2), &device)?
                .is_none()
        );

        // Reset-only physics DR samples on both startup and reset calls in Train.
        let reset_only_cfg = EventManagerCfg {
            terms: vec![EventTermCfg {
                name: "reset_physics".into(),
                mode: EventMode::Reset,
                term: EventTerm::RandomizePhysics {
                    mass_scale: [0.9, 1.1],
                    kp_scale: [1.0, 1.0],
                    kv_scale: [1.0, 1.0],
                    motor_strength_scale: [1.0, 1.0],
                    joint_friction_scale: [1.0, 1.0],
                    restitution_range: [0.0, 0.0],
                },
                preserve_on_play: false,
            }],
        };
        let reset_em = EventManager::compile(&reset_only_cfg)?;
        assert!(!reset_em.has_startup_dr());
        assert!(reset_em.eval_reset_params().is_none());
        assert!(
            reset_em
                .sample_startup_physics_dr(2, Mode::Train, 1.0, Key::seed(3), &device)?
                .is_some()
        );
        assert!(
            reset_em
                .sample_reset_physics_dr(2, Mode::Train, 1.0, Key::seed(4), &device)?
                .is_some()
        );

        // Interval push dispatch across 3 worlds:
        // - World 0: upright (z = 0.75), not done -> pushed (non-zero root vel)
        // - World 1: upright (z = 0.75), done = true -> skipped (stays zero)
        // - World 2: fallen/low (z = 0.20), not done -> gated out by UprightGrounded (stays zero)
        let qpos = Tensor::from_data(
            TensorData::new(
                vec![
                    0.0_f32, 0.0, 0.75, 1.0, 0.0, 0.0, 0.0, 0.0, // world 0
                    0.0, 0.0, 0.75, 1.0, 0.0, 0.0, 0.0, 0.0, // world 1
                    0.0, 0.0, 0.20, 1.0, 0.0, 0.0, 0.0, 0.0, // world 2
                ],
                [3, 8],
            ),
            &device,
        );
        let qvel = Tensor::zeros([3, 7], &device);
        let done = Tensor::from_data(TensorData::new(vec![false, true, false], [3]), &device);
        let pushed =
            em.apply_interval_pushes(&qvel, &qpos, &done, None, 1.0, Key::seed(17), &device)?;
        let v = floats(pushed)?;
        let w0_norm: f32 = v[0..6].iter().map(|x| x.abs()).sum();
        let w1_norm: f32 = v[7..13].iter().map(|x| x.abs()).sum();
        let w2_norm: f32 = v[14..20].iter().map(|x| x.abs()).sum();
        assert!(w0_norm > 1e-3, "world 0 should be pushed: {:?}", &v[0..6]);
        assert!(
            w1_norm < 1e-6,
            "done world 1 must not be pushed: {:?}",
            &v[7..13]
        );
        assert!(
            w2_norm < 1e-6,
            "low world 2 must be gated out: {:?}",
            &v[14..20]
        );
        // Non-root joint velocity column (index 6) stays untouched.
        assert_eq!(v[6], 0.0);
        Ok(())
    }
}
