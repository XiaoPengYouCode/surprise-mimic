//! Header and compile-time map generation, ported from
//! `nablaengine.forest_engine.source` (`tree_header`, `joint_header`, `header`).
//!
//! The text is kept byte-for-byte compatible with the upstream generator so it
//! can be diffed before the CubeCL emitter replaces the C declarations.

use nabla_layout::Layout;
use nabla_model::EngineModel;

/// A kinematic tree: first DOF and DOF count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tree {
    pub start: usize,
    pub dofs: usize,
}

pub fn trees(model: &EngineModel) -> Vec<Tree> {
    let n = model.bodies.len();
    let mut children = vec![Vec::new(); n];
    for body in 1..n {
        children[model.bodies[body].parent].push(body);
    }
    let mut roots: Vec<usize> = children[0].clone();
    roots.sort_unstable();
    roots
        .into_iter()
        .map(|root| Tree {
            start: model.bodies[root].dofadr,
            dofs: subtree_dofs(model, &children, root),
        })
        .collect()
}

fn subtree_dofs(model: &EngineModel, children: &[Vec<usize>], body: usize) -> usize {
    model.bodies[body].dofnum
        + children[body]
            .iter()
            .map(|&child| subtree_dofs(model, children, child))
            .sum::<usize>()
}

pub fn tree_header(model: &EngineModel) -> String {
    let trees = trees(model);
    let ntree = trees.len();
    let maxtd = trees.iter().map(|tree| tree.dofs).max().unwrap_or(0);

    let of = trees
        .iter()
        .enumerate()
        .map(|(i, tree)| {
            format!(
                "if ((t) == {i}) {{ (o) = {}; (n) = {}; }}",
                tree.start, tree.dofs
            )
        })
        .collect::<Vec<_>>()
        .join(" ");
    let mut start = "0".to_owned();
    for tree in trees.iter().skip(1) {
        start = format!("((i) >= {} ? {} : {start})", tree.start, tree.start);
    }
    let mut tid = "0".to_owned();
    for (i, tree) in trees.iter().enumerate().skip(1) {
        tid = format!("((i) >= {} ? {i} : {tid})", tree.start);
    }

    format!(
        "#define NTREE {ntree}\n#define MAXTD {maxtd}\n#define TREE_ID(i) {tid}\n\
         #define TREE_OF(t, o, n) do {{ (o) = 0; (n) = 0; {of} }} while (0)\n\
         #define TREE_START(i) {start}\n"
    )
}

fn body_set(bodies: &[usize]) -> String {
    if bodies.is_empty() {
        return "0".to_owned();
    }
    if bodies.len() <= 3 {
        return format!(
            "({})",
            bodies
                .iter()
                .map(|body| format!("(b) == {body}"))
                .collect::<Vec<_>>()
                .join(" || ")
        );
    }
    let max = *bodies.iter().max().unwrap();
    if max < 64 {
        let mask: u64 = bodies.iter().fold(0, |mask, &body| mask | (1u64 << body));
        return format!("((int)((0x{mask:x}ULL >> (b)) & 1ULL))");
    }
    let lo: u64 = bodies
        .iter()
        .filter(|&&b| b < 64)
        .fold(0, |m, &b| m | (1u64 << b));
    let hi: u64 = bodies
        .iter()
        .filter(|&&b| b >= 64)
        .fold(0, |m, &b| m | (1u64 << (b - 64)));
    format!("((int)((b) < 64 ? (0x{lo:x}ULL >> (b)) & 1ULL : (0x{hi:x}ULL >> ((b) - 64)) & 1ULL))")
}

pub fn joint_header(model: &EngineModel, layout: &Layout) -> String {
    let free: Vec<usize> = (1..model.bodies.len())
        .filter(|&b| layout.jtype[b] == 0)
        .collect();
    let slide: Vec<usize> = (1..model.bodies.len())
        .filter(|&b| layout.jtype[b] == 2)
        .collect();

    let fd: Vec<usize> = free.iter().map(|&body| model.bodies[body].dofadr).collect();
    let mut dq = Vec::new();
    for body in 1..model.bodies.len() {
        if layout.jtype[body] == 0 {
            continue;
        }
        let info = &model.bodies[body];
        if info.jntnum == 0 {
            continue;
        }
        let joint = &model.joints[info.jntadr];
        dq.push((joint.dofadr, joint.qposadr));
    }
    let closed_dqadr = fd.len() <= 3
        && dq
            .iter()
            .all(|&(dof, qadr)| qadr == dof + fd.iter().filter(|&&f| dof >= f + 6).count());
    let dqadr = if closed_dqadr {
        let mut expr = "(i)".to_owned();
        for &f in &fd {
            expr.push_str(&format!(" + ((i) >= {})", f + 6));
        }
        format!("({expr})")
    } else {
        "(c_dqadr[i])".to_owned()
    };
    let free_dof = if closed_dqadr && !fd.is_empty() {
        let pred = fd
            .iter()
            .map(|&f| format!("((i) >= {f} && (i) < {})", f + 6))
            .collect::<Vec<_>>()
            .join(" || ");
        format!("#define JT_FREE_DOF(i) ({pred})  // (with the closed-form DQADR only)\n")
    } else {
        String::new()
    };

    let mut act = Vec::new();
    for (a, actuator) in model.actuators.iter().enumerate() {
        if actuator.trntype != 0 {
            continue;
        }
        if let Some(target) = actuator.target
            && let Some(joint) = model.joints.get(target)
        {
            act.push((joint.dofadr, a));
        }
    }
    act.sort_unstable();
    let act_of = if act.is_empty() {
        "(-1)".to_owned()
    } else {
        let d0 = act[0].0;
        let a0 = act[0].1;
        let n = act.len();
        let contiguous = act
            .iter()
            .enumerate()
            .all(|(k, &(d, a))| d == d0 + k && a == a0 + k);
        if contiguous {
            let hi = if d0 + n == layout.armature.len() {
                String::new()
            } else {
                format!(" && (i) < {}", d0 + n)
            };
            if d0 == 0 && hi.is_empty() {
                format!("((i) - {})", d0 - a0)
            } else {
                format!("((i) >= {d0}{hi} ? (i) - {} : -1)", d0 - a0)
            }
        } else {
            "(c_act[i])".to_owned()
        }
    };

    format!(
        "#ifndef DK_FOREST_SPEC\n\
         #define DK_FOREST_SPEC 1  // the model's joint types and dof maps at compile time (source.joint_header); 0: the tables\n\
         #endif\n\
         #if DK_FOREST_SPEC\n\
         #define JT_FREE_B(b) {}\n\
         #define JT_SLIDE_B(b) {}\n\
         #define JT_OF(b) (JT_FREE_B(b) ? JFREE : JT_SLIDE_B(b) ? JSLIDE : JHINGE)\n\
         #define DQADR(i) {dqadr}\n\
         {free_dof}\
         #define ACT_OF(i) {act_of}\n\
         #else\n\
         #define JT_OF(b) (c_jtype[b])\n\
         #define DQADR(i) (c_dqadr[i])\n\
         #define ACT_OF(i) (c_act[i])\n\
         #endif\n",
        body_set(&free),
        body_set(&slide),
    )
}

pub fn header(model: &EngineModel, layout: &Layout, wpb: usize) -> String {
    let (nb, nq, nv, nu) = (
        model.bodies.len(),
        model.init_qpos.len(),
        layout.armature.len(),
        model.actuators.len(),
    );
    let mut text = format!(
        "\n#include <cuda_runtime.h>\n\
         #define NB {nb}\n#define NQ {nq}\n#define NV {nv}\n#define NU {nu}\n\
         #define MAXD {}\n#define WPB {wpb}\n\
         #define NTRI (NV * (NV + 1) / 2)\n\
         #define NCH {}\n\
         #define TRI(i, j) ((i) * ((i) + 1) / 2 + (j))  // packed lower triangle, j <= i\n",
        layout.max_depth,
        layout.topology.child_width(),
    );
    text.push_str(&tree_header(model));
    text.push_str(
        r#"
#ifndef DKC
#define DKC __device__  // where the model arrays live: global memory (L1-cached), as lanes index them by pair, body or
                       // dof (divergent addresses serialize in __constant__ memory); -DDKC=__constant__ for comparison
#endif
DKC int c_parent[NB], c_depth[NB], c_qadr[NB], c_dadr[NB], c_nchild[NB], c_child[NB * NCH], c_nanc[NB],
    c_anc[NB * 12];
DKC float c_pos[NB * 3], c_quat[NB * 4], c_axis[NB * 3], c_ipos[NB * 3], c_iquat[NB * 4], c_mass[NB],
    c_inert[NB * 3], c_grav[3], c_armature[NV], c_kp[NV], c_kv[NV], c_frclim[NV], c_misc[2];
DKC int c_jtype[NB], c_root[NB], c_act[NV], c_dqadr[NV];  // the forest's (CONST_LAYOUT)
DKC float c_kq[NV], c_afrc[NV], c_ctrlr[NV * 2], c_damp[NV], c_gcomp[NB];
#define JFREE 0
#define JHINGE 1
#define JSLIDE 2
"#,
    );
    text.push_str(&joint_header(model, layout));
    text
}
