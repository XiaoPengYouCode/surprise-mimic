use burn::tensor::{Device, Tensor, TensorData};
use std::sync::Arc;
use std::time::Instant;
use surprise_engine::{
    Domain, PhysicsDr, RayPose, RenderContextCfg, State as Physics, StepResult,
    create_render_context, get_depth, refit_bvh, render,
};
use surprise_lab::assets::Model;
use surprise_lab::envs::mdp;
use surprise_lab::envs::{
    ManagerBasedRlEnv, ManagerBasedRlEnvCfg, Mode, ObsGroupCfg, PhysicsBackend, VecEnv,
};
use surprise_lab::scene::{RigidObjectCfg, RigidObjectShape};
use surprise_lab::sensors::{
    CameraConvention, CameraDataType, CameraOffsetCfg, DepthClippingBehavior,
    PinholeCameraPatternCfg, RayCasterCamera, RayCasterCameraCfg, build_scene_render_context,
};
use surprise_model::{Body, EngineModel, Geom, GeomType, Options, attach_mjcf_cameras};

const HEAD_CAM_XML: &str = r#"
<mujoco>
  <worldbody>
    <body name="torso_link">
      <camera name="head_depth" pos="0.12 0.0 0.05" quat="0.5 0.5 -0.5 -0.5" fovy="70" resolution="48 32"/>
    </body>
  </worldbody>
</mujoco>
"#;

fn select_device() -> (&'static str, Device) {
    #[cfg(all(target_os = "macos", feature = "metal"))]
    {
        if let Ok(dev) = surprise_engine::ForestEngine::default_device() {
            return ("Metal", dev);
        }
    }
    ("CPU Flex", Device::flex())
}

fn default_body(name: &str, parent: usize) -> Body {
    Body {
        name: name.into(),
        parent,
        pos: [0.0; 3],
        quat: [1.0, 0.0, 0.0, 0.0],
        ipos: [0.0; 3],
        iquat: [1.0, 0.0, 0.0, 0.0],
        mass: 1.0,
        inertia: [0.1; 3],
        gravcomp: 0.0,
        jntnum: 0,
        jntadr: 0,
        dofnum: 0,
        dofadr: 0,
        geomnum: 0,
        geomadr: 0,
        rootid: 0,
        weldid: 0,
    }
}

fn static_geom(name: &str, kind: GeomType, pos: [f64; 3], size: [f64; 3], group: i32) -> Geom {
    Geom {
        name: name.into(),
        kind,
        body: 0,
        size,
        pos,
        quat: [1.0, 0.0, 0.0, 0.0],
        rbound: 0.0,
        friction: [1.0, 0.005, 0.0001],
        condim: 3,
        solmix: 1.0,
        solref: [0.02, 1.0],
        solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
        margin: 0.0,
        gap: 0.0,
        priority: 0,
        contype: 1,
        conaffinity: 1,
        group,
        dataid: -1,
    }
}

fn build_minimal_engine_model() -> Result<EngineModel, Box<dyn std::error::Error>> {
    let mut model = EngineModel {
        robot: "depth_scene".into(),
        source: "inline".into(),
        bodies: vec![default_body("world", 0), default_body("torso_link", 0)],
        joints: Vec::new(),
        dofs: Vec::new(),
        geoms: vec![
            static_geom(
                "floor",
                GeomType::Plane,
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                0,
            ),
            static_geom(
                "box_left",
                GeomType::Box,
                [2.4, -0.75, 0.8],
                [0.35, 0.35, 0.8],
                1,
            ),
            static_geom(
                "sphere_mid",
                GeomType::Sphere,
                [2.0, 0.15, 0.9],
                [0.42, 0.0, 0.0],
                1,
            ),
            static_geom(
                "cyl_right",
                GeomType::Cylinder,
                [3.2, 0.95, 1.0],
                [0.35, 1.0, 0.0],
                1,
            ),
            static_geom(
                "back_wall",
                GeomType::Box,
                [5.0, 0.0, 1.5],
                [0.2, 3.0, 1.5],
                1,
            ),
        ],
        pairs: Vec::new(),
        actuators: Vec::new(),
        options: Options {
            timestep: 0.002,
            gravity: [0.0, 0.0, -9.81],
            integrator: 0,
            solver: 0,
            cone: 0,
            iterations: 10,
            ls_iterations: 10,
            tolerance: 1e-6,
            ls_tolerance: 1e-6,
            impratio: 1.0,
            ccd_iterations: 10,
            disableflags: 0,
            enableflags: 0,
            noslip_iterations: 0,
            noslip_tolerance: 1e-6,
        },
        init_qpos: Vec::new(),
        foot_pairs: Vec::new(),
        foot_geoms: Vec::new(),
        com_body: "torso_link".into(),
        substeps_per_control_step: 1,
        mujoco_version: "3.0".into(),
        meshes: Vec::new(),
        hfields: Vec::new(),
        box_terrains: Vec::new(),
        equalities: Vec::new(),
        tendons: Vec::new(),
        cameras: Vec::new(),
    };
    let ncam = attach_mjcf_cameras(&mut model, HEAD_CAM_XML)?;
    assert_eq!(ncam, 1);
    Ok(model)
}

struct PlayBackend {
    dt: f32,
}

impl PhysicsBackend for PlayBackend {
    type Tape = ();

    fn forward_with_dr(
        &self,
        state: &Physics,
        _ctrl: &Tensor<2>,
        _domain: &Domain,
        _dr: Option<&PhysicsDr>,
    ) -> surprise_lab::Result<StepResult> {
        let [n, nq] = state.qpos.dims();
        let dev = state.qpos.device();
        let mut delta = vec![0.0f32; nq];
        delta[0] = 0.05 * self.dt;
        let step_t = Tensor::from_data(TensorData::new(delta, [1, nq]), &dev);
        Ok(StepResult {
            state: Physics {
                qpos: state.qpos.clone() + step_t,
                qvel: state.qvel.clone(),
                warm: state.warm.clone(),
            },
            contact_forces: Tensor::zeros([n, 2], &dev),
        })
    }

    fn step_with_dr(
        &self,
        state: &Physics,
        ctrl: &Tensor<2>,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
    ) -> surprise_lab::Result<(StepResult, Self::Tape)> {
        Ok((self.forward_with_dr(state, ctrl, domain, dr)?, ()))
    }

    fn vjp_with_dr(
        &self,
        _tape: &Self::Tape,
        _domain: &Domain,
        _dr: Option<&PhysicsDr>,
        dq_out: &Tensor<2>,
        dv_out: &Tensor<2>,
    ) -> surprise_lab::Result<(Tensor<2>, Tensor<2>, Tensor<2>)> {
        let [n, _] = dq_out.dims();
        Ok((
            dq_out.clone(),
            dv_out.clone(),
            Tensor::zeros([n, 1], &dq_out.device()),
        ))
    }
}

fn print_ascii_depth(depth: &[f32], height: usize, width: usize, max_dist: f32) {
    const SHADES: &[u8] = b"@%#*+=-:. ";
    for r in 0..height {
        let mut line = String::with_capacity(width);
        for c in 0..width {
            let d = depth[r * width + c];
            let ch = if !d.is_finite() || d <= 0.0 || d >= max_dist * 0.999 {
                ' '
            } else {
                let norm = ((d - 0.8) / (max_dist - 0.8)).clamp(0.0, 1.0);
                let idx =
                    ((norm * ((SHADES.len() - 1) as f32)).round() as usize).min(SHADES.len() - 1);
                SHADES[idx] as char
            };
            line.push(ch);
        }
        println!("  |{line}|");
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (dev_label, device) = select_device();
    println!("=== Play Depth Camera ({dev_label}) ===");

    let num_worlds = 64usize;
    let engine_model = build_minimal_engine_model()?;
    let rc_cfg = RenderContextCfg {
        max_dist: 12.0,
        ..RenderContextCfg::default()
    };
    let mut rc = create_render_context(&engine_model, rc_cfg, &device)?;
    let [cam_w, cam_h] = rc.camera_resolution(0)?;
    assert_eq!([cam_w, cam_h], [48, 32]);

    let mut xpos_data = Vec::with_capacity(num_worlds * 2 * 3);
    let mut xquat_data = Vec::with_capacity(num_worlds * 2 * 4);
    for w in 0..num_worlds {
        let x_off = -0.2 + 0.01 * (w as f32);
        xpos_data.extend_from_slice(&[0.0, 0.0, 0.0, x_off, 0.0, 1.05]);
        xquat_data.extend_from_slice(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
    }
    let pose = RayPose {
        xpos: Tensor::from_data(TensorData::new(xpos_data, [num_worlds, 2, 3]), &device),
        xquat: Tensor::from_data(TensorData::new(xquat_data, [num_worlds, 2, 4]), &device),
    };

    refit_bvh(&mut rc, Some(&pose))?;
    render(&mut rc, None)?;
    let warmup = get_depth(&rc, 0, 0.0)?;
    let _ = warmup.try_into_data()?.try_into_vec::<f32>()?;

    let iters = 20usize;
    let t0 = Instant::now();
    for _ in 0..iters {
        refit_bvh(&mut rc, Some(&pose))?;
        render(&mut rc, None)?;
    }
    let depth_t = get_depth(&rc, 0, 0.0)?;
    let depth_vals = depth_t.clone().try_into_data()?.try_into_vec::<f32>()?;
    let elapsed = t0.elapsed().as_secs_f64();

    assert_eq!(depth_t.dims(), [num_worlds, cam_h as usize, cam_w as usize]);
    assert!(depth_vals.iter().all(|v| v.is_finite()));
    let hits = depth_vals.iter().filter(|&&v| v > 0.0).count();
    assert!(hits > 0);
    let total_rays = (num_worlds * (cam_w as usize) * (cam_h as usize) * iters) as f64;
    let ms_per_render = (elapsed * 1e3) / (iters as f64);
    let mrays_per_sec = total_rays / elapsed / 1e6;
    println!(
        "[Part 1: mjwarp API] worlds={num_worlds} res={cam_w}x{cam_h} hits={hits}/{} ({:.1}%) {:.2} ms/render ({:.2} Mrays/s)",
        depth_vals.len(),
        100.0 * (hits as f64) / (depth_vals.len() as f64),
        ms_per_render,
        mrays_per_sec,
    );

    let obstacles = vec![
        RigidObjectCfg {
            name: "box_left".into(),
            shape: RigidObjectShape::Box {
                half_extents: [0.35, 0.35, 0.8],
            },
            mass: 0.0,
            init_pos: [2.4, -0.75, 0.8],
            init_quat: [1.0, 0.0, 0.0, 0.0],
            is_static: true,
        },
        RigidObjectCfg {
            name: "sphere_mid".into(),
            shape: RigidObjectShape::Sphere { radius: 0.42 },
            mass: 0.0,
            init_pos: [2.0, 0.15, 0.9],
            init_quat: [1.0, 0.0, 0.0, 0.0],
            is_static: true,
        },
        RigidObjectCfg {
            name: "cyl_right".into(),
            shape: RigidObjectShape::Cylinder {
                radius: 0.35,
                half_height: 1.0,
            },
            mass: 0.0,
            init_pos: [3.2, 0.95, 1.0],
            init_quat: [1.0, 0.0, 0.0, 0.0],
            is_static: true,
        },
        RigidObjectCfg {
            name: "back_wall".into(),
            shape: RigidObjectShape::Box {
                half_extents: [0.2, 3.0, 1.5],
            },
            mass: 0.0,
            init_pos: [5.0, 0.0, 1.5],
            init_quat: [1.0, 0.0, 0.0, 0.0],
            is_static: true,
        },
    ];
    let max_dist = 10.0f32;
    let standalone_rc = Arc::new(build_scene_render_context(None, &obstacles, &[], &device)?);
    let standalone_cam = RayCasterCamera::new(
        RayCasterCameraCfg {
            body_name: None,
            camera_name: None,
            offset: CameraOffsetCfg {
                pos: [0.12, 0.0, 0.05],
                rot: [0.5, 0.5, -0.5, -0.5],
                convention: CameraConvention::OpenGl,
            },
            pattern: PinholeCameraPatternCfg::from_model_camera(&engine_model.cameras[0], 48, 32)?,
            data_types: vec![
                CameraDataType::DistanceToImagePlane,
                CameraDataType::DistanceToCamera,
                CameraDataType::Normals,
            ],
            min_distance: 0.0,
            max_distance: max_dist,
            depth_clipping_behavior: DepthClippingBehavior::Max,
            drift_range: [0.0, 0.0],
            rot_noise_deg: [0.0; 3],
            depth_noise: 0.0,
            dropout_prob: 0.0,
            delay_steps: 0,
            update_period: 0.0,
            exclude_self_body: false,
            target: Default::default(),
        },
        standalone_rc,
        &device,
    )?;
    let bench_pos = Tensor::from_data(TensorData::new(vec![0.0f32, 0.0, 1.05], [1, 3]), &device)
        .repeat_dim(0, num_worlds);
    let bench_quat = Tensor::from_data(
        TensorData::new(vec![1.0f32, 0.0, 0.0, 0.0], [1, 4]),
        &device,
    )
    .repeat_dim(0, num_worlds);
    let _ = standalone_cam
        .cast(&bench_pos, &bench_quat, None, None, None)?
        .ray_hits_w
        .try_into_data()?
        .try_into_vec::<f32>()?;
    let t_cast = Instant::now();
    let mut last_cast = None;
    for _ in 0..iters {
        last_cast = Some(standalone_cam.cast(&bench_pos, &bench_quat, None, None, None)?);
    }
    let _ = last_cast
        .as_ref()
        .and_then(|d| d.distance_to_image_plane.as_ref())
        .ok_or("missing standalone depth")?
        .clone()
        .try_into_data()?
        .try_into_vec::<f32>()?;
    let cast_elapsed = t_cast.elapsed().as_secs_f64();
    let cast_ms = (cast_elapsed * 1e3) / (iters as f64);
    let cast_mrays = ((num_worlds * 48 * 32 * iters) as f64) / cast_elapsed / 1e6;
    println!(
        "[Part 2a: standalone RayCasterCamera::cast] worlds={num_worlds} res=48x32 {cast_ms:.2} ms/cast ({cast_mrays:.2} Mrays/s)"
    );

    let mut g1 = Model::new()?;
    let attached = g1.attach_mjcf_cameras(HEAD_CAM_XML)?;
    assert_eq!(attached, 1);

    let mut cfg = ManagerBasedRlEnvCfg::velocity_flat().into_play();
    cfg.sensors.sensors.clear();
    cfg.rewards.terms.clear();
    cfg.terminations.terms.clear();
    cfg.commands.terms.clear();
    cfg.curriculum.terms.clear();
    cfg.metrics.terms.clear();
    cfg.observations.groups.clear();
    cfg.scene.rigid_objects = obstacles;
    cfg.sensors = cfg.sensors.ray_caster_camera(
        "head_cam",
        RayCasterCameraCfg {
            body_name: None,
            camera_name: Some("head_depth".into()),
            offset: Default::default(),
            pattern: PinholeCameraPatternCfg {
                focal_length: 24.0,
                horizontal_aperture: 20.955,
                vertical_aperture: None,
                horizontal_aperture_offset: 0.0,
                vertical_aperture_offset: 0.0,
                height: 32,
                width: 48,
            },
            data_types: vec![
                CameraDataType::DistanceToImagePlane,
                CameraDataType::DistanceToCamera,
                CameraDataType::Normals,
            ],
            min_distance: 0.0,
            max_distance: max_dist,
            depth_clipping_behavior: DepthClippingBehavior::Max,
            drift_range: [0.0, 0.0],
            rot_noise_deg: [0.0; 3],
            depth_noise: 0.0,
            dropout_prob: 0.0,
            delay_steps: 0,
            update_period: 0.0,
            exclude_self_body: true,
            target: Default::default(),
        },
    );
    cfg.observations.groups.push(ObsGroupCfg {
        name: "depth".into(),
        history_len: 1,
        enable_corruption: false,
        terms: vec![mdp::observations::ray_caster_camera_depth(
            "head_depth_obs",
            false,
            Some("head_cam".into()),
        )],
    });

    let mut env = ManagerBasedRlEnv::new(
        PlayBackend {
            dt: cfg.sim.control_dt as f32,
        },
        g1,
        cfg,
        num_worlds,
        Mode::Eval,
        42,
        &device,
    )?;
    env.set_auto_reset(false);
    env.set_skip_rewards(true);
    let _ = env.reset(None)?;
    let act_dim = env.action_spec().dim;
    let zero_action = Tensor::zeros([num_worlds, act_dim], &device);

    let _ = env.step(&zero_action)?;
    let steps = 20usize;
    let t1 = Instant::now();
    let mut last_obs = None;
    for _ in 0..steps {
        let out = env.step(&zero_action)?;
        last_obs = Some(out.obs);
    }
    let cam_data = env
        .sensor_state()
        .readings
        .ray_caster_camera(Some("head_cam"))
        .ok_or("missing head_cam reading")?;
    let plane_t = cam_data
        .distance_to_image_plane
        .as_ref()
        .ok_or("missing distance_to_image_plane")?;
    let cam_t = cam_data
        .distance_to_camera
        .as_ref()
        .ok_or("missing distance_to_camera")?;
    let norm_t = cam_data.normals.as_ref().ok_or("missing normals")?;
    let plane_vals = plane_t.clone().try_into_data()?.try_into_vec::<f32>()?;
    let cam_vals = cam_t.clone().try_into_data()?.try_into_vec::<f32>()?;
    let norm_vals = norm_t.clone().try_into_data()?.try_into_vec::<f32>()?;
    let lab_elapsed = t1.elapsed().as_secs_f64();

    let [n_p, h_p, w_p] = plane_t.dims();
    assert_eq!([n_p, h_p, w_p], [num_worlds, 32, 48]);
    assert_eq!(cam_t.dims(), [num_worlds, 32, 48]);
    assert_eq!(norm_t.dims(), [num_worlds, 32, 48, 3]);
    assert!(norm_vals.iter().all(|v| v.is_finite()));
    for (&dp, &dc) in plane_vals.iter().zip(cam_vals.iter()) {
        assert!(dp.is_finite() && dc.is_finite());
        assert!(
            dp <= dc + 1e-4,
            "expected distance_to_image_plane ({dp}) <= distance_to_camera ({dc})"
        );
    }

    let depth_obs = last_obs
        .as_ref()
        .and_then(|o| o.get("depth"))
        .ok_or("missing depth obs group")?;
    assert_eq!(depth_obs.dims(), [num_worlds, h_p * w_p]);

    let w0_len = h_p * w_p;
    let w0 = &plane_vals[..w0_len];
    let hit_vals: Vec<f32> = w0
        .iter()
        .copied()
        .filter(|&d| d < max_dist * 0.999)
        .collect();
    let hit_ratio = 100.0 * (hit_vals.len() as f64) / (w0_len as f64);
    let min_d = hit_vals.iter().copied().fold(f32::INFINITY, f32::min);
    let max_d = hit_vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mean_d = hit_vals.iter().sum::<f32>() / (hit_vals.len().max(1) as f32);
    let lab_ms = (lab_elapsed * 1e3) / (steps as f64);
    let lab_mrays = ((num_worlds * w0_len * steps) as f64) / lab_elapsed / 1e6;

    println!(
        "[Part 2b: ManagerBasedRlEnv RayCasterCamera] worlds={num_worlds} obs={:?} depth(min/mean/max)={min_d:.2}/{mean_d:.2}/{max_d:.2}m hit={hit_ratio:.1}% {lab_ms:.2} ms/step ({lab_mrays:.2} Mrays/s)",
        depth_obs.dims(),
    );
    println!("World 0 ASCII depth (48x32, near=@ far=. sky=blank):");
    print_ascii_depth(w0, h_p, w_p, max_dist);
    Ok(())
}
