use burn::tensor::{Device, Tensor, TensorData};
use std::sync::Arc;
use std::time::Instant;
use surprise_engine::{
    Domain, PhysicsDr, RayFilter, RayGeom, RenderContext, RenderContextCfg, State as Physics,
    StepResult, ray, rays,
};
use surprise_lab::assets::Model;
use surprise_lab::envs::mdp;
use surprise_lab::envs::{
    ManagerBasedRlEnv, ManagerBasedRlEnvCfg, Mode, ObsGroupCfg, PhysicsBackend, VecEnv,
};
use surprise_lab::scene::{RigidObjectCfg, RigidObjectShape};
use surprise_lab::sensors::{
    GridOrdering, GridPatternCfg, LidarPatternCfg, OffsetCfg, RayAlignment, RayCaster,
    RayCasterCfg, RayPatternCfg, build_scene_render_context,
};
use surprise_lab::terrains::{SubTerrainCfg, SubTerrainEntry, TerrainCfg, TerrainGeneratorCfg};
use surprise_model::{GeomType, MeshData};

fn select_device() -> (&'static str, Device) {
    #[cfg(all(target_os = "macos", feature = "metal"))]
    {
        if let Ok(dev) = surprise_engine::ForestEngine::default_device() {
            return ("Metal", dev);
        }
    }
    ("CPU Flex", Device::flex())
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
        delta[0] = 0.08 * self.dt;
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

fn print_lidar_topdown(pos_w: [f32; 3], hits_w: &[f32], distances: &[f32], max_dist: f32) {
    let grid_n = 25usize;
    let half_span = 5.0f32;
    let mut canvas = vec![vec![' '; grid_n]; grid_n];
    for row in &mut canvas {
        row[grid_n / 2] = '.';
    }
    canvas[grid_n / 2].fill('.');
    for (i, &d) in distances.iter().enumerate() {
        if d >= max_dist * 0.999 {
            continue;
        }
        let hx = hits_w[i * 3] - pos_w[0];
        let hy = hits_w[i * 3 + 1] - pos_w[1];
        let hz = hits_w[i * 3 + 2];
        let col = (((hx + half_span) / (2.0 * half_span)) * ((grid_n - 1) as f32)).round() as isize;
        let row = (((half_span - hy) / (2.0 * half_span)) * ((grid_n - 1) as f32)).round() as isize;
        if col >= 0 && (col as usize) < grid_n && row >= 0 && (row as usize) < grid_n {
            let sym = if hz > 0.35 { '#' } else { '*' };
            let slot = &mut canvas[row as usize][col as usize];
            if *slot != '#' {
                *slot = sym;
            }
        }
    }
    canvas[grid_n / 2][grid_n / 2] = 'R';
    for row in &canvas {
        let line: String = row.iter().collect();
        println!("  |{line}|");
    }
}

fn print_height_grid(heights: &[f32], nx: usize, ny: usize) {
    const BARS: &[u8] = b" .:-=+*#%@";
    let min_h = heights.iter().copied().fold(f32::INFINITY, f32::min);
    let max_h = heights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let span = (max_h - min_h).max(1e-4);
    for iy in (0..ny).rev() {
        let mut line = String::with_capacity(nx * 2);
        for ix in 0..nx {
            let v = heights[iy * nx + ix];
            let norm = ((v - min_h) / span).clamp(0.0, 1.0);
            let idx = ((norm * ((BARS.len() - 1) as f32)).round() as usize).min(BARS.len() - 1);
            line.push(BARS[idx] as char);
            line.push(' ');
        }
        println!("  |{line}|");
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (dev_label, device) = select_device();
    println!("=== Play LiDAR & Height-Scan RayCast ({dev_label}) ===");

    let pyramid = MeshData {
        name: "pyramid".into(),
        vert: vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [0.0, 0.0, 2.0],
        ],
        face: vec![
            [0, 1, 4],
            [1, 2, 4],
            [2, 3, 4],
            [3, 0, 4],
            [0, 3, 2],
            [0, 2, 1],
        ],
    };
    let geoms = vec![
        RayGeom {
            kind: GeomType::Plane,
            body: 0,
            pos: [0.0, 0.0, 0.0],
            quat: [1.0, 0.0, 0.0, 0.0],
            size: [0.0, 0.0, 0.0],
            rbound: 0.0,
            group: 0,
            dataid: -1,
        },
        RayGeom {
            kind: GeomType::Box,
            body: 0,
            pos: [3.0, 0.0, 1.0],
            quat: [1.0, 0.0, 0.0, 0.0],
            size: [0.5, 0.5, 1.0],
            rbound: 0.0,
            group: 1,
            dataid: -1,
        },
        RayGeom {
            kind: GeomType::Sphere,
            body: 0,
            pos: [0.0, 4.0, 1.0],
            quat: [1.0, 0.0, 0.0, 0.0],
            size: [0.6, 0.0, 0.0],
            rbound: 0.0,
            group: 1,
            dataid: -1,
        },
        RayGeom {
            kind: GeomType::Cylinder,
            body: 0,
            pos: [-3.0, 0.0, 1.0],
            quat: [1.0, 0.0, 0.0, 0.0],
            size: [0.5, 1.0, 0.0],
            rbound: 0.0,
            group: 1,
            dataid: -1,
        },
        RayGeom {
            kind: GeomType::Mesh,
            body: 0,
            pos: [0.0, -4.0, 0.0],
            quat: [1.0, 0.0, 0.0, 0.0],
            size: [1.0, 1.0, 1.0],
            rbound: 0.0,
            group: 1,
            dataid: 0,
        },
    ];
    let rc = RenderContext::from_parts(
        geoms,
        vec![pyramid],
        Vec::new(),
        Vec::new(),
        RenderContextCfg::default(),
        &device,
    )?;

    let p1_worlds = 128usize;
    let pnt_one = [
        0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
    ];
    let vec_one = [
        0.0f32, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0,
    ];
    let pnt = Tensor::from_data(TensorData::new(pnt_one.to_vec(), [1, 5, 3]), &device)
        .repeat_dim(0, p1_worlds);
    let dir = Tensor::from_data(TensorData::new(vec_one.to_vec(), [1, 5, 3]), &device)
        .repeat_dim(0, p1_worlds);
    let filter = RayFilter {
        geomgroup: None,
        flg_static: true,
        max_dist: 20.0,
        compute_normal: true,
    };

    let out = rays(&rc, None, &pnt, &dir, &filter, None)?;
    let dists = out.dist.try_into_data()?.try_into_vec::<f32>()?;
    let gids = out.geomid.try_into_data()?.try_into_vec::<i32>()?;
    let norms = out
        .normal
        .ok_or("missing normals")?
        .try_into_data()?
        .try_into_vec::<f32>()?;

    let expected_dist = [1.0f32, 2.5, 3.4, 2.5, 3.5];
    let expected_gid = [0i32, 1, 2, 3, 4];
    for w in 0..p1_worlds {
        for r in 0..5 {
            let d = dists[w * 5 + r];
            let g = gids[w * 5 + r];
            let nx = norms[(w * 5 + r) * 3];
            let ny = norms[(w * 5 + r) * 3 + 1];
            let nz = norms[(w * 5 + r) * 3 + 2];
            let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
            assert!(
                (d - expected_dist[r]).abs() < 1e-3,
                "world {w} ray {r} dist={d} expected={}",
                expected_dist[r]
            );
            assert_eq!(g, expected_gid[r]);
            assert!((nlen - 1.0).abs() < 1e-3, "non-unit normal len={nlen}");
        }
    }

    let single_pnt = Tensor::from_data(TensorData::new(vec![0.0f32, 0.0, 1.0], [1, 3]), &device)
        .repeat_dim(0, p1_worlds);
    let single_dir = Tensor::from_data(TensorData::new(vec![1.0f32, 0.0, 0.0], [1, 3]), &device)
        .repeat_dim(0, p1_worlds);
    let single_out = ray(&rc, None, &single_pnt, &single_dir, &filter, -1)?;
    let s_dists = single_out.dist.try_into_data()?.try_into_vec::<f32>()?;
    let s_gids = single_out.geomid.try_into_data()?.try_into_vec::<i32>()?;
    assert!(s_dists.iter().all(|&d| (d - 2.5).abs() < 1e-3));
    assert!(s_gids.iter().all(|&g| g == 1));
    println!(
        "[Part 1: mjwarp rays/ray] worlds={p1_worlds} verified Plane/Box/Sphere/Cylinder/Mesh hits, geomids, and unit normals"
    );

    let g1 = Model::new()?;
    let terrain_cfg = TerrainCfg::Generator(TerrainGeneratorCfg {
        seed: 7,
        num_rows: 2,
        num_cols: 2,
        tile_size: [6.0, 6.0],
        horizontal_scale: 0.1,
        border_width: 1.0,
        curriculum: false,
        sub_terrains: vec![
            SubTerrainEntry {
                name: "wave".into(),
                proportion: 0.5,
                cfg: SubTerrainCfg::Wave {
                    amplitude: 0.12,
                    num_waves: 2.0,
                },
            },
            SubTerrainEntry {
                name: "rough".into(),
                proportion: 0.5,
                cfg: SubTerrainCfg::RandomUniform {
                    min_height: -0.06,
                    max_height: 0.06,
                    step: 0.01,
                    downsampled_scale: 0.4,
                },
            },
        ],
    });
    let preview_terrain = terrain_cfg.generate()?.ok_or("missing terrain")?;
    let sp = preview_terrain.spawns[0];
    let sx = sp[0] as f32;
    let sy = sp[1] as f32;
    let sz = sp[2] as f32;

    let obstacles = vec![
        RigidObjectCfg {
            name: "pillar_front".into(),
            shape: RigidObjectShape::Box {
                half_extents: [0.35, 0.45, 0.9],
            },
            mass: 0.0,
            init_pos: [sx + 2.3, sy + 0.2, sz + 0.9],
            init_quat: [1.0, 0.0, 0.0, 0.0],
            is_static: true,
        },
        RigidObjectCfg {
            name: "boulder_left".into(),
            shape: RigidObjectShape::Sphere { radius: 0.55 },
            mass: 0.0,
            init_pos: [sx + 0.4, sy + 2.2, sz + 0.65],
            init_quat: [1.0, 0.0, 0.0, 0.0],
            is_static: true,
        },
        RigidObjectCfg {
            name: "post_back_right".into(),
            shape: RigidObjectShape::Cylinder {
                radius: 0.4,
                half_height: 1.0,
            },
            mass: 0.0,
            init_pos: [sx - 2.0, sy - 1.5, sz + 1.0],
            init_quat: [1.0, 0.0, 0.0, 0.0],
            is_static: true,
        },
    ];
    let lidar_max = 12.0f32;
    let lidar_cfg = RayCasterCfg {
        body_name: Some("torso_link".into()),
        camera_name: None,
        offset: OffsetCfg {
            pos: [0.0, 0.0, 0.15],
            rot: [1.0, 0.0, 0.0, 0.0],
        },
        ray_alignment: RayAlignment::Base,
        pattern: RayPatternCfg::Lidar(LidarPatternCfg {
            channels: 16,
            vertical_fov_range: [-25.0, 15.0],
            horizontal_fov_range: [-180.0, 180.0],
            horizontal_res: 5.0,
        }),
        max_distance: lidar_max,
        drift_range: [0.0, 0.0],
        update_period: 0.0,
        exclude_self_body: true,
        compute_normals: true,
        target: Default::default(),
    };
    let grid_cfg = RayCasterCfg {
        body_name: None,
        camera_name: None,
        offset: OffsetCfg {
            pos: [0.0, 0.0, 2.0],
            rot: [1.0, 0.0, 0.0, 0.0],
        },
        ray_alignment: RayAlignment::Yaw,
        pattern: RayPatternCfg::Grid(GridPatternCfg {
            resolution: 0.2,
            size: [2.4, 1.6],
            direction: [0.0, 0.0, -1.0],
            ordering: GridOrdering::Xy,
        }),
        max_distance: 10.0,
        drift_range: [0.0, 0.0],
        update_period: 0.0,
        exclude_self_body: true,
        compute_normals: false,
        target: Default::default(),
    };

    let num_worlds = 64usize;
    let standalone_rc = Arc::new(build_scene_render_context(
        Some(&preview_terrain),
        &obstacles,
        &[],
        &device,
    )?);
    let standalone_lidar = RayCaster::new(lidar_cfg.clone(), Arc::clone(&standalone_rc), &device)?;
    let standalone_grid = RayCaster::new(grid_cfg.clone(), standalone_rc, &device)?;
    assert_eq!(standalone_grid.shape(), [9, 13]);
    let bench_pos = Tensor::from_data(TensorData::new(vec![sx, sy, sz + 1.0], [1, 3]), &device)
        .repeat_dim(0, num_worlds);
    let bench_quat = Tensor::from_data(
        TensorData::new(vec![1.0f32, 0.0, 0.0, 0.0], [1, 4]),
        &device,
    )
    .repeat_dim(0, num_worlds);
    let _ = standalone_lidar
        .cast(&bench_pos, &bench_quat, None, None, None)?
        .distances
        .try_into_data()?
        .try_into_vec::<f32>()?;
    let bench_iters = 20usize;
    let t_cast = Instant::now();
    let mut last_l = None;
    let mut last_g = None;
    for _ in 0..bench_iters {
        last_l = Some(standalone_lidar.cast(&bench_pos, &bench_quat, None, None, None)?);
        last_g = Some(standalone_grid.cast(&bench_pos, &bench_quat, None, None, None)?);
    }
    let _ = last_l
        .as_ref()
        .ok_or("missing standalone lidar")?
        .distances
        .clone()
        .try_into_data()?
        .try_into_vec::<f32>()?;
    let _ = last_g
        .as_ref()
        .ok_or("missing standalone grid")?
        .distances
        .clone()
        .try_into_data()?
        .try_into_vec::<f32>()?;
    let cast_elapsed = t_cast.elapsed().as_secs_f64();
    let cast_rays = num_worlds * (standalone_lidar.num_rays() + standalone_grid.num_rays());
    let cast_ms = (cast_elapsed * 1e3) / (bench_iters as f64);
    let cast_mrays = ((cast_rays * bench_iters) as f64) / cast_elapsed / 1e6;
    println!(
        "[Part 2a: standalone RayCaster::cast (LiDAR+Grid)] worlds={num_worlds} rays/world={} {cast_ms:.2} ms/cast ({cast_mrays:.2} Mrays/s)",
        standalone_lidar.num_rays() + standalone_grid.num_rays(),
    );

    let mut cfg = ManagerBasedRlEnvCfg::velocity_flat().into_play();
    cfg.sensors.sensors.clear();
    cfg.rewards.terms.clear();
    cfg.terminations.terms.clear();
    cfg.commands.terms.clear();
    cfg.curriculum.terms.clear();
    cfg.metrics.terms.clear();
    cfg.observations.groups.clear();
    cfg.terrain = terrain_cfg;
    cfg.scene.rigid_objects = obstacles;
    cfg.sensors = cfg
        .sensors
        .ray_caster("lidar_3d", lidar_cfg)
        .ray_caster("terrain_grid", grid_cfg);
    cfg.observations.groups.push(ObsGroupCfg {
        name: "perception".into(),
        history_len: 1,
        enable_corruption: false,
        terms: vec![
            mdp::observations::ray_caster_distances("lidar_dist", Some("lidar_3d".into())),
            mdp::observations::ray_caster_height_scan(
                "grid_hscan",
                2.0,
                Some("terrain_grid".into()),
            ),
        ],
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
    let t0 = Instant::now();
    let mut last_obs = None;
    for _ in 0..steps {
        let out = env.step(&zero_action)?;
        last_obs = Some(out.obs);
    }
    let lidar = env
        .sensor_state()
        .readings
        .ray_caster(Some("lidar_3d"))
        .ok_or("missing lidar_3d reading")?;
    let grid = env
        .sensor_state()
        .readings
        .ray_caster(Some("terrain_grid"))
        .ok_or("missing terrain_grid reading")?;
    let lidar_pos = lidar.pos_w.clone().try_into_data()?.try_into_vec::<f32>()?;
    let lidar_hits = lidar
        .ray_hits_w
        .clone()
        .try_into_data()?
        .try_into_vec::<f32>()?;
    let lidar_dists = lidar
        .distances
        .clone()
        .try_into_data()?
        .try_into_vec::<f32>()?;
    let grid_hits = grid
        .ray_hits_w
        .clone()
        .try_into_data()?
        .try_into_vec::<f32>()?;
    let grid_dists = grid
        .distances
        .clone()
        .try_into_data()?
        .try_into_vec::<f32>()?;
    let elapsed = t0.elapsed().as_secs_f64();

    let lidar_rays = env.sensors().ray_caster_dim(Some("lidar_3d"));
    let grid_rays = env.sensors().ray_caster_dim(Some("terrain_grid"));
    assert_eq!(lidar_rays, 16 * 72);
    assert_eq!(grid_rays, 13 * 9);
    assert!(
        grid_dists.iter().all(|&d| d < 9.99),
        "expected 100% hit rate on downward terrain_grid height scan"
    );
    let obs_t = last_obs
        .as_ref()
        .and_then(|o| o.get("perception"))
        .ok_or("missing perception obs group")?;
    assert_eq!(obs_t.dims(), [num_worlds, lidar_rays + grid_rays]);

    let w0_dists = &lidar_dists[..lidar_rays];
    let w0_hits = &lidar_hits[..lidar_rays * 3];
    let w0_pos = [lidar_pos[0], lidar_pos[1], lidar_pos[2]];
    let hit_count = w0_dists.iter().filter(|&&d| d < lidar_max * 0.999).count();
    let hit_pct = 100.0 * (hit_count as f64) / (lidar_rays as f64);
    let min_d = w0_dists.iter().copied().fold(f32::INFINITY, f32::min);
    let mean_d = w0_dists
        .iter()
        .copied()
        .filter(|&d| d < lidar_max * 0.999)
        .sum::<f32>()
        / (hit_count.max(1) as f32);

    let total_rays_per_step = num_worlds * (lidar_rays + grid_rays);
    let ms_per_step = (elapsed * 1e3) / (steps as f64);
    let mrays_per_sec = ((total_rays_per_step * steps) as f64) / elapsed / 1e6;

    println!(
        "[Part 2b: ManagerBasedRlEnv LiDAR + Grid] worlds={num_worlds} lidar={lidar_rays} grid={grid_rays} (100% hit) obs={:?} hit={hit_pct:.1}% min={min_d:.2}m mean={mean_d:.2}m {ms_per_step:.2} ms/step ({mrays_per_sec:.2} Mrays/s)",
        obs_t.dims(),
    );
    println!("World 0 LiDAR top-down scatter (+/-5m, R=robot, #=obstacle, *=ground):");
    print_lidar_topdown(w0_pos, w0_hits, w0_dists, lidar_max);

    let w0_grid_z: Vec<f32> = (0..grid_rays).map(|i| grid_hits[i * 3 + 2]).collect();
    println!("World 0 terrain height-scan grid (13x9, low='.' high='@'):");
    print_height_grid(&w0_grid_z, 13, 9);
    Ok(())
}
