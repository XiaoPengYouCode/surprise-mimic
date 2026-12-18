use burn::tensor::{Bool, DType, Device, Int, Tensor, TensorData};

use crate::optim::LrScheduleCfg;
use crate::{Error, Result};

/// Default per-update target step size (rad) for position-controlled actuators.
pub const DEFAULT_POSITION_DELTA: f64 = 0.03;

/// Default velocity target step size as a fraction of the velocity group's RMS `action_scale`.
pub const DEFAULT_VELOCITY_DELTA_FRACTION: f64 = 0.08;

/// Physical control domain of an actuator channel in SurprisePO.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ActionKind {
    /// Position-controlled joint (action scale in radians).
    Position,
    /// Velocity-controlled joint such as a wheel (action scale in rad/s).
    Velocity,
}

/// A homogeneous subset of action channels sharing one physical unit and target step size.
#[derive(Clone, Debug, PartialEq)]
pub struct ActionGroup {
    kind: ActionKind,
    indices: Vec<usize>,
    indices_u32: Vec<u32>,
    delta: f64,
}

impl ActionGroup {
    /// Construct a validated action group with at least one joint and a finite positive `delta`.
    pub fn new(kind: ActionKind, indices: Vec<usize>, delta: f64) -> Result<Self> {
        if indices.is_empty() {
            return Err(Error::Invalid(
                "action group must contain at least one joint".into(),
            ));
        }
        if !delta.is_finite()
            || delta <= 0.0
            || !((DEFAULT_POSITION_DELTA / delta) as f32).is_finite()
        {
            return Err(Error::Invalid(format!(
                "action group delta must be finite and > 0, got {delta}"
            )));
        }
        let indices_u32 = indices
            .iter()
            .map(|&idx| {
                u32::try_from(idx).map_err(|_| Error::Invalid("joint index overflow".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            kind,
            indices,
            indices_u32,
            delta,
        })
    }

    #[must_use]
    pub const fn kind(&self) -> ActionKind {
        self.kind
    }

    #[must_use]
    pub fn indices(&self) -> &[usize] {
        &self.indices
    }

    #[must_use]
    pub const fn delta(&self) -> f64 {
        self.delta
    }
}

/// Partition of a robot's action vector into physically homogeneous [`ActionGroup`]s.
///
/// Isolates cotangent clipping, RMS target scaling, and actor regression weighting
/// across groups with incompatible physical units (for example, `rad` legs vs `rad/s` wheels).
#[derive(Clone, Debug, PartialEq)]
pub struct ActionLayout {
    joints: usize,
    groups: Vec<ActionGroup>,
    inverse_perm: Vec<u32>,
}

impl ActionLayout {
    /// Default single-group layout treating all joints as position actuators with `delta = 0.03 rad`.
    pub fn uniform_position(joints: usize) -> Result<Self> {
        if joints == 0 {
            return Err(Error::Invalid(
                "action layout must have at least one joint".into(),
            ));
        }
        let group = ActionGroup::new(
            ActionKind::Position,
            (0..joints).collect(),
            DEFAULT_POSITION_DELTA,
        )?;
        Self::new(joints, vec![group])
    }

    /// Construct a validated layout from an explicit disjoint partition of `0..joints`.
    pub fn new(joints: usize, groups: Vec<ActionGroup>) -> Result<Self> {
        if joints == 0 {
            return Err(Error::Invalid(
                "action layout must have at least one joint".into(),
            ));
        }
        if groups.is_empty() {
            return Err(Error::Invalid(
                "action layout must contain at least one group".into(),
            ));
        }
        let _ = u32::try_from(joints).map_err(|_| Error::Invalid("too many joints".into()))?;
        let mut seen = vec![false; joints];
        let mut inverse_perm = vec![0u32; joints];
        let mut cat_pos = 0u32;
        for group in &groups {
            for &idx in &group.indices {
                let slot = seen.get_mut(idx).ok_or_else(|| {
                    Error::Invalid(format!(
                        "action group index {idx} out of bounds for {joints} joints"
                    ))
                })?;
                if *slot {
                    return Err(Error::Invalid(format!(
                        "duplicate joint index {idx} in action layout"
                    )));
                }
                *slot = true;
                inverse_perm[idx] = cat_pos;
                cat_pos += 1;
            }
        }
        if let Some(missing) = seen.iter().position(|&covered| !covered) {
            return Err(Error::Invalid(format!(
                "action layout does not cover joint index {missing}"
            )));
        }
        Ok(Self {
            joints,
            groups,
            inverse_perm,
        })
    }

    /// Build an [`ActionLayout`] by partitioning joints into `Position` and `Velocity` groups.
    ///
    /// * `Position` joints use `position_delta.unwrap_or(DEFAULT_POSITION_DELTA)` (`0.03 rad`).
    /// * `Velocity` joints use `velocity_delta.unwrap_or(0.08 * rms(velocity_scales))`.
    pub fn from_kinds_and_scales(
        kinds: &[ActionKind],
        scales: &[f64],
        position_delta: Option<f64>,
        velocity_delta: Option<f64>,
    ) -> Result<Self> {
        if kinds.is_empty() {
            return Err(Error::Invalid(
                "action kinds and scales must be non-empty".into(),
            ));
        }
        if kinds.len() != scales.len() {
            return Err(Error::ShapeMismatch {
                context: "action scales",
                expected: kinds.len().to_string(),
                actual: scales.len().to_string(),
            });
        }
        if let Some(bad) = scales.iter().find(|s| !s.is_finite() || **s <= 0.0) {
            return Err(Error::Invalid(format!(
                "action scale must be finite and > 0, got {bad}"
            )));
        }
        let mut pos_indices = Vec::new();
        let mut vel_indices = Vec::new();
        for (idx, &kind) in kinds.iter().enumerate() {
            match kind {
                ActionKind::Position => pos_indices.push(idx),
                ActionKind::Velocity => vel_indices.push(idx),
            }
        }
        let mut groups = Vec::with_capacity(2);
        if !pos_indices.is_empty() {
            let delta = position_delta.unwrap_or(DEFAULT_POSITION_DELTA);
            groups.push(ActionGroup::new(ActionKind::Position, pos_indices, delta)?);
        }
        if !vel_indices.is_empty() {
            let delta = match velocity_delta {
                Some(explicit) => explicit,
                None => {
                    let count = u32::try_from(vel_indices.len())
                        .map_err(|_| Error::Invalid("too many joints".into()))?;
                    let mean_sq = vel_indices
                        .iter()
                        .map(|&idx| scales[idx] * scales[idx])
                        .sum::<f64>()
                        / f64::from(count);
                    DEFAULT_VELOCITY_DELTA_FRACTION * mean_sq.sqrt()
                }
            };
            groups.push(ActionGroup::new(ActionKind::Velocity, vel_indices, delta)?);
        }
        Self::new(kinds.len(), groups)
    }

    #[must_use]
    pub const fn joints(&self) -> usize {
        self.joints
    }

    #[must_use]
    pub fn groups(&self) -> &[ActionGroup] {
        &self.groups
    }

    /// True when this layout matches the legacy single position group (`delta = 0.03 rad`).
    #[must_use]
    pub fn is_single_default_position(&self) -> bool {
        self.groups.len() == 1
            && self.groups[0].kind == ActionKind::Position
            && (self.groups[0].delta - DEFAULT_POSITION_DELTA).abs() == 0.0
    }

    /// Per-joint multiplier `DEFAULT_POSITION_DELTA / delta_g` used to make actor regression
    /// residuals `(out - y) * scale / delta_g` dimensionless across groups while keeping
    /// default position-only robots bit-exact with `((out - y) * scale)^2`.
    #[must_use]
    pub fn regression_scale_factors(&self) -> Vec<f32> {
        let mut factors = vec![1.0f32; self.joints];
        for group in &self.groups {
            let factor = (DEFAULT_POSITION_DELTA / group.delta) as f32;
            for &idx in &group.indices {
                factors[idx] = factor;
            }
        }
        factors
    }
}

/// Clips each row's norm to three times the median norm of nonzero rows.
pub fn clip_cotangents(rows: &Tensor<2>) -> Result<Tensor<2>> {
    if rows.dtype() != DType::F32 {
        return Err(Error::Invalid("action cotangents must be FP32".into()));
    }
    if rows.dims()[0] == 0 {
        return Ok(rows.clone());
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    if crate::cube_clip::supported(rows) {
        if !rows.is_autodiff() {
            return Ok(crate::cube_clip::clip_rows_no_autodiff(rows));
        }
        let batch = rows.dims()[0];
        let norms = rows.clone().square().sum_dim(1).sqrt();
        let cap_t = crate::cube_clip::median_cap(&norms);
        let active = cap_t.clone().greater_equal_elem(0.0);
        let safe_cap = cap_t.mask_fill(active.clone().bool_not(), 0.0);
        let nan = norms.clone().is_nan();
        // The median is fixed for reverse mode. Keep the derivative of the row's own norm.
        let scale = ((norms + 1e-30).recip() * safe_cap.autodiff())
            .clamp_max(1.)
            .mask_fill(nan, f32::NAN)
            .mask_fill(active.bool_not().expand([batch, 1]), 1.0);
        return Ok(rows.clone() * scale);
    }
    clip_cotangents_reference(rows)
}

pub(crate) fn clip_cotangents_reference(rows: &Tensor<2>) -> Result<Tensor<2>> {
    if rows.dtype() != DType::F32 {
        return Err(Error::Invalid("action cotangents must be FP32".into()));
    }
    if rows.dims()[0] == 0 {
        return Ok(rows.clone());
    }
    let norms = rows.clone().square().sum_dim(1).sqrt();
    let data = norms.clone().without_autodiff().try_into_data()?;
    let values = data.try_into_vec::<f32>()?;
    let mut live: Vec<_> = values.into_iter().filter(|value| *value > 0.).collect();
    if live.is_empty() {
        return Ok(rows.clone());
    }
    let mid = live.len() / 2;
    let even = live.len().is_multiple_of(2);
    let (lower, center, _) = live.select_nth_unstable_by(mid, f32::total_cmp);
    let median = if even {
        (*center + lower.iter().copied().fold(f32::NEG_INFINITY, f32::max)) * 0.5
    } else {
        *center
    };
    let cap = 3. * median;
    if !cap.is_finite() {
        return Ok(rows.clone());
    }
    // The median is fixed for reverse mode. Keep the derivative of the row's own norm.
    let nan = norms.clone().is_nan();
    let scale = ((norms + 1e-30).recip() * cap)
        .clamp_max(1.)
        .mask_fill(nan, f32::NAN);
    Ok(rows.clone() * scale)
}

/// Clips each action group's row norms independently to three times that group's median norm.
///
/// For single-group layouts this delegates directly to [`clip_cotangents`].
pub fn clip_cotangents_grouped(rows: &Tensor<2>, layout: &ActionLayout) -> Result<Tensor<2>> {
    let [batch, joints] = rows.dims();
    if joints != layout.joints() {
        return Err(Error::ShapeMismatch {
            context: "action cotangents",
            expected: format!("[{batch}, {}]", layout.joints()),
            actual: format!("{:?}", rows.dims()),
        });
    }
    if layout.groups().len() == 1 {
        return clip_cotangents(rows);
    }
    if rows.dtype() != DType::F32 {
        return Err(Error::Invalid("action cotangents must be FP32".into()));
    }
    if batch == 0 {
        return Ok(rows.clone());
    }
    let device = rows.device();
    let mut clipped = Vec::with_capacity(layout.groups().len());
    for group in layout.groups() {
        let col_ix = indices(&group.indices_u32, &device);
        let slice = rows.clone().select(1, col_ix);
        clipped.push(clip_cotangents(&slice)?);
    }
    let combined = Tensor::cat(clipped, 1);
    let inv_ix = indices(&layout.inverse_perm, &device);
    Ok(combined.select(1, inv_ix))
}

/// Computes TD(lambda) targets for a time-major window.
pub fn td_lambda(
    reward: &Tensor<2>,
    terminal: &Tensor<2, Bool>,
    done: &Tensor<2, Bool>,
    next_value: &Tensor<2>,
) -> Result<Tensor<2>> {
    let [horizon, worlds] = reward.dims();
    if horizon == 0 || worlds == 0 {
        return Err(Error::Invalid(
            "TD(lambda) requires nonempty time-major windows".into(),
        ));
    }
    for (context, shape) in [
        ("td_lambda terminal", terminal.dims()),
        ("td_lambda done", done.dims()),
        ("td_lambda next_value", next_value.dims()),
    ] {
        if shape != reward.dims() {
            return Err(Error::ShapeMismatch {
                context,
                expected: format!("{:?}", reward.dims()),
                actual: format!("{shape:?}"),
            });
        }
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    if let Some(out) = crate::cube_ops::try_td_lambda(reward, terminal, done, next_value) {
        return Ok(out);
    }
    Ok(td_lambda_reference(reward, terminal, done, next_value))
}

pub(crate) fn td_lambda_reference(
    reward: &Tensor<2>,
    terminal: &Tensor<2, Bool>,
    done: &Tensor<2, Bool>,
    next_value: &Tensor<2>,
) -> Tensor<2> {
    let [horizon, _] = reward.dims();
    let row = |tensor: &Tensor<2>, time| {
        tensor
            .clone()
            .slice_dim(0, time..time + 1)
            .squeeze_dim::<1>(0)
    };
    let mut next = row(next_value, horizon - 1);
    let mut targets = Vec::with_capacity(horizon);
    for time in (0..horizon).rev() {
        let value = row(next_value, time);
        let done = done
            .clone()
            .slice_dim(0, time..time + 1)
            .squeeze_dim::<1>(0);
        let term = terminal
            .clone()
            .slice_dim(0, time..time + 1)
            .squeeze_dim::<1>(0)
            .float()
            .cast(DType::F32);
        let boot = value.clone() * 0.05 + next.mask_where(done, value) * 0.95;
        next = row(reward, time) + boot * (term * -0.99 + 0.99);
        targets.push(next.clone());
    }
    targets.reverse();
    Tensor::stack(targets, 0)
}

#[cfg(test)]
pub(crate) fn action_targets(
    actions: &Tensor<2>,
    grads: &Tensor<2>,
    scale: &Tensor<1>,
    update: u32,
) -> Result<(Tensor<2>, Tensor<1>)> {
    action_targets_with_delta(
        actions,
        grads,
        scale,
        update,
        DEFAULT_POSITION_DELTA,
        &LrScheduleCfg::from_scratch(),
    )
}

fn action_targets_with_delta(
    actions: &Tensor<2>,
    grads: &Tensor<2>,
    scale: &Tensor<1>,
    update: u32,
    base_delta: f64,
    schedule: &LrScheduleCfg,
) -> Result<(Tensor<2>, Tensor<1>)> {
    let [_, joints] = actions.dims();
    if grads.dims() != actions.dims() {
        return Err(Error::ShapeMismatch {
            context: "action target grads",
            expected: format!("{:?}", actions.dims()),
            actual: format!("{:?}", grads.dims()),
        });
    }
    if scale.dims() != [joints] {
        return Err(Error::ShapeMismatch {
            context: "action scale",
            expected: format!("[{joints}]"),
            actual: format!("{:?}", scale.dims()),
        });
    }
    let g = grads.clone().neg();
    let g = g.clone().mask_fill(g.is_finite().bool_not(), 0.);
    let live = g
        .clone()
        .square()
        .sum_dim(1)
        .squeeze_dim::<1>(1)
        .greater_scalar(0.)
        .float()
        .cast(DType::F32);
    let g = clip_cotangents(&g)?;
    let n = live.clone().sum().clamp_min(1.)
        * f64::from(u32::try_from(joints).map_err(|_| Error::Invalid("too many joints".into()))?);
    let sum_square = (g.clone() * scale.clone().unsqueeze_dim(0)).square().sum();
    let rms = (sum_square / n + 1e-30).sqrt().unsqueeze_dim(0);
    let delta = base_delta * schedule.decay_fraction(f64::from(update), schedule.trust_step_floor);
    Ok((actions.clone() + g / rms * delta, live))
}

pub(crate) fn action_targets_grouped(
    actions: &Tensor<2>,
    grads: &Tensor<2>,
    scale: &Tensor<1>,
    update: u32,
    layout: &ActionLayout,
    schedule: &LrScheduleCfg,
) -> Result<(Tensor<2>, Tensor<1>)> {
    let [batch, joints] = actions.dims();
    if joints != layout.joints() {
        return Err(Error::ShapeMismatch {
            context: "action targets",
            expected: format!("[{batch}, {}]", layout.joints()),
            actual: format!("{:?}", actions.dims()),
        });
    }
    if grads.dims() != actions.dims() {
        return Err(Error::ShapeMismatch {
            context: "action target grads",
            expected: format!("{:?}", actions.dims()),
            actual: format!("{:?}", grads.dims()),
        });
    }
    if scale.dims() != [joints] {
        return Err(Error::ShapeMismatch {
            context: "action scale",
            expected: format!("[{joints}]"),
            actual: format!("{:?}", scale.dims()),
        });
    }
    if layout.groups().len() == 1 {
        return action_targets_with_delta(
            actions,
            grads,
            scale,
            update,
            layout.groups()[0].delta,
            schedule,
        );
    }
    let device = actions.device();
    let g = grads.clone().neg();
    let g = g.clone().mask_fill(g.is_finite().bool_not(), 0.);
    let live = g
        .clone()
        .square()
        .sum_dim(1)
        .squeeze_dim::<1>(1)
        .greater_scalar(0.)
        .float()
        .cast(DType::F32);
    let decay = schedule.decay_fraction(f64::from(update), schedule.trust_step_floor);
    let mut steps = Vec::with_capacity(layout.groups().len());
    for group in layout.groups() {
        let col_ix = indices(&group.indices_u32, &device);
        let g_grp = clip_cotangents(&g.clone().select(1, col_ix.clone()))?;
        let s_grp = scale.clone().select(0, col_ix);
        let live_grp = g_grp
            .clone()
            .square()
            .sum_dim(1)
            .squeeze_dim::<1>(1)
            .greater_scalar(0.)
            .float()
            .cast(DType::F32);
        let group_joints = u32::try_from(group.indices.len())
            .map_err(|_| Error::Invalid("too many joints".into()))?;
        let n_grp = live_grp.sum().clamp_min(1.) * f64::from(group_joints);
        let sum_square = (g_grp.clone() * s_grp.unsqueeze_dim(0)).square().sum();
        let rms = (sum_square / n_grp + 1e-30).sqrt().unsqueeze_dim(0);
        let delta = group.delta * decay;
        steps.push(g_grp / rms * delta);
    }
    let inv_ix = indices(&layout.inverse_perm, &device);
    let step = Tensor::cat(steps, 1).select(1, inv_ix);
    Ok((actions.clone() + step, live))
}

pub(crate) fn indices(indices: &[u32], device: &Device) -> Tensor<1, Int> {
    Tensor::from_data(
        TensorData::new(
            indices.iter().copied().map(i64::from).collect(),
            [indices.len()],
        ),
        device,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_and_clipping_match_reference_examples() -> Result<()> {
        let d = &Device::flex();
        let input = Tensor::from_data([[0f32, 0.], [1., 0.], [0., 2.], [0., 3.], [100., 0.]], d);
        let got = clip_cotangents(&input)?
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        assert_eq!(&got[..8], &[0., 0., 1., 0., 0., 2., 0., 3.]);
        assert!((got[8] - 7.5).abs() < 1e-6);

        let action = Tensor::zeros([4, 2], d);
        let grad = Tensor::from_data([[0f32, 0.], [1., 1.], [1., 1.], [100., 100.]], d);
        let scale = Tensor::from_data([2f32, 0.5], d);
        let (target, live) = action_targets(&action, &grad, &scale, 0)?;
        assert_eq!(
            live.into_data().try_into_vec::<f32>().unwrap(),
            [0., 1., 1., 1.]
        );
        let target = target.into_data().try_into_vec::<f32>().unwrap();
        assert!(target[2] < 0.);
        assert!((target[6] / target[2] - 3.).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn td_lambda_matches_reference_for_falls_and_time_limits() -> Result<()> {
        let d = &Device::flex();
        let reward = Tensor::from_data([[1f32, 2.], [3., 4.], [5., 6.]], d);
        let next_value = Tensor::from_data([[3f32, 1.], [5., 2.], [0.5, 4.]], d);
        let terminal = Tensor::from_data([[false, false], [true, false], [false, false]], d);
        let done = Tensor::from_data([[false, false], [true, true], [false, false]], d);
        let got = td_lambda(&reward, &terminal, &done, &next_value)?
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        for (value, expected) in got.into_iter().zip([3.97, 7.67369, 3., 5.98, 5.495, 9.96]) {
            assert!((value - expected).abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn single_default_position_layout_matches_legacy_bit_exact() -> Result<()> {
        let d = &Device::flex();
        let layout = ActionLayout::uniform_position(4)?;
        assert!(layout.is_single_default_position());
        let action = Tensor::from_data([[0.1f32, -0.2, 0.3, -0.4]; 4], d);
        let grad = Tensor::from_data(
            [
                [0f32, 0., 0., 0.],
                [1., -2., 0.5, 0.25],
                [-0.5, 1.5, -1., 2.],
                [50., -40., 30., -20.],
            ],
            d,
        );
        let scale = Tensor::from_data([0.25f32, 0.5, 0.3, 0.4], d);

        let legacy_clip = clip_cotangents(&grad)?
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let grouped_clip = clip_cotangents_grouped(&grad, &layout)?
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        assert_eq!(legacy_clip, grouped_clip);

        let (legacy_t, legacy_l) = action_targets(&action, &grad, &scale, 123)?;
        let sched = LrScheduleCfg::from_scratch();
        let (grouped_t, grouped_l) =
            action_targets_grouped(&action, &grad, &scale, 123, &layout, &sched)?;
        assert_eq!(
            legacy_t.into_data().try_into_vec::<f32>().unwrap(),
            grouped_t.into_data().try_into_vec::<f32>().unwrap()
        );
        assert_eq!(
            legacy_l.into_data().try_into_vec::<f32>().unwrap(),
            grouped_l.into_data().try_into_vec::<f32>().unwrap()
        );
        Ok(())
    }

    #[test]
    fn grouped_clip_isolates_position_from_velocity_spikes() -> Result<()> {
        let d = &Device::flex();
        // Beni-like layout: 5 position joints [0, 1, 2, 3, 6], 2 velocity wheels [4, 5].
        let kinds = [
            ActionKind::Position,
            ActionKind::Position,
            ActionKind::Position,
            ActionKind::Position,
            ActionKind::Velocity,
            ActionKind::Velocity,
            ActionKind::Position,
        ];
        let scales = [0.25, 0.25, 0.25, 0.25, 20.0, 20.0, 0.5];
        let layout = ActionLayout::from_kinds_and_scales(&kinds, &scales, None, None)?;
        assert_eq!(layout.groups().len(), 2);
        assert_eq!(layout.groups()[0].indices(), &[0, 1, 2, 3, 6]);
        assert_eq!(layout.groups()[1].indices(), &[4, 5]);
        assert!((layout.groups()[0].delta() - 0.03).abs() < 1e-12);
        assert!((layout.groups()[1].delta() - 1.6).abs() < 1e-12);

        // Row 3 has a 1000x velocity spike while its position cotangent stays completely normal.
        let rows = Tensor::from_data(
            [
                [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5],
                [1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.5],
                [1.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.5],
                [1.0, 0.0, 0.0, 0.0, 1000.0, 0.0, 0.5],
            ],
            d,
        );
        let got = clip_cotangents_grouped(&rows, &layout)?
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        // Row 3 (offset 21): position entries [0, 6] are untouched, velocity [4] is clipped to 3 * median([1,2,3,1000]) = 3 * 2.5 = 7.5.
        assert!((got[21] - 1.0).abs() < 1e-6);
        assert!((got[27] - 0.5).abs() < 1e-6);
        assert!((got[25] - 7.5).abs() < 1e-5);
        assert!((got[26]).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn grouped_action_targets_isolate_scales_and_apply_per_group_deltas() -> Result<()> {
        let d = &Device::flex();
        let kinds = [
            ActionKind::Position,
            ActionKind::Position,
            ActionKind::Position,
            ActionKind::Position,
            ActionKind::Velocity,
            ActionKind::Velocity,
            ActionKind::Position,
        ];
        let scales = [0.25, 0.25, 0.25, 0.25, 20.0, 20.0, 0.5];
        let layout = ActionLayout::from_kinds_and_scales(&kinds, &scales, None, None)?;

        let action = Tensor::zeros([4, 7], d);
        // Velocity gradients are 100x larger AND velocity scale is 80x larger.
        let grad = Tensor::from_data(
            [
                [1.0f32, -1.0, 0.5, -0.5, 100.0, -100.0, 0.2],
                [1.0, -1.0, 0.5, -0.5, 100.0, -100.0, 0.2],
                [1.0, -1.0, 0.5, -0.5, 100.0, -100.0, 0.2],
                [1.0, -1.0, 0.5, -0.5, 100.0, -100.0, 0.2],
            ],
            d,
        );
        let scale_t = Tensor::from_data([0.25f32, 0.25, 0.25, 0.25, 20.0, 20.0, 0.5], d);
        let sched = LrScheduleCfg::from_scratch();
        let (target, live) = action_targets_grouped(&action, &grad, &scale_t, 0, &layout, &sched)?;
        assert_eq!(
            live.into_data().try_into_vec::<f32>().unwrap(),
            [1., 1., 1., 1.]
        );
        let vals = target.into_data().try_into_vec::<f32>().unwrap();

        // Check physical RMS step for each group independently (update=0 -> fraction=1.0).
        let pos_idx = [0usize, 1, 2, 3, 6];
        let vel_idx = [4usize, 5];
        let pos_rms = (pos_idx
            .iter()
            .map(|&j| {
                let phys = f64::from(vals[j]) * scales[j];
                phys * phys
            })
            .sum::<f64>()
            / pos_idx.len() as f64)
            .sqrt();
        let vel_rms = (vel_idx
            .iter()
            .map(|&j| {
                let phys = f64::from(vals[j]) * scales[j];
                phys * phys
            })
            .sum::<f64>()
            / vel_idx.len() as f64)
            .sqrt();
        assert!((pos_rms - 0.03).abs() < 1e-5, "pos_rms={pos_rms}");
        assert!((vel_rms - 1.6).abs() < 1e-4, "vel_rms={vel_rms}");
        Ok(())
    }

    #[test]
    fn action_layout_rejects_invalid_partitions_and_deltas() {
        assert!(ActionLayout::uniform_position(0).is_err());
        assert!(ActionGroup::new(ActionKind::Position, vec![], 0.03).is_err());
        assert!(ActionGroup::new(ActionKind::Position, vec![0], 0.0).is_err());
        assert!(ActionGroup::new(ActionKind::Position, vec![0], -0.1).is_err());
        assert!(ActionGroup::new(ActionKind::Position, vec![0], f64::NAN).is_err());
        // Duplicate index
        let g1 = ActionGroup::new(ActionKind::Position, vec![0, 1], 0.03).unwrap();
        let g2 = ActionGroup::new(ActionKind::Velocity, vec![1, 2], 1.0).unwrap();
        assert!(ActionLayout::new(3, vec![g1, g2]).is_err());
        // Missing index
        let g3 = ActionGroup::new(ActionKind::Position, vec![0, 2], 0.03).unwrap();
        assert!(ActionLayout::new(3, vec![g3]).is_err());
        // Out of bounds
        let g4 = ActionGroup::new(ActionKind::Position, vec![0, 3], 0.03).unwrap();
        assert!(ActionLayout::new(2, vec![g4]).is_err());
    }
}
