use cubecl::prelude::*;

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
struct Vec3 {
    x: f32,
    y: f32,
    z: f32,
}

#[cube]
impl Vec3 {
    fn new(x: f32, y: f32, z: f32) -> Self {
        Vec3 { x, y, z }
    }

    fn zero() -> Self {
        Vec3::new(0.0, 0.0, 0.0)
    }

    fn load(input: &[f32], i: usize) -> Self {
        Vec3::new(input[i], input[i + 1], input[i + 2])
    }

    fn store(self, output: &mut [f32], i: usize) {
        output[i] = self.x;
        output[i + 1] = self.y;
        output[i + 2] = self.z;
    }

    fn add(self, b: Self) -> Self {
        Vec3::new(self.x + b.x, self.y + b.y, self.z + b.z)
    }

    fn sub(self, b: Self) -> Self {
        Vec3::new(self.x - b.x, self.y - b.y, self.z - b.z)
    }

    fn scale(self, s: f32) -> Self {
        Vec3::new(self.x * s, self.y * s, self.z * s)
    }

    fn div(self, s: f32) -> Self {
        Vec3::new(self.x / s, self.y / s, self.z / s)
    }

    fn dot(self, b: Self) -> f32 {
        self.x * b.x + self.y * b.y + self.z * b.z
    }

    fn cross(self, b: Self) -> Self {
        Vec3::new(
            self.y * b.z - self.z * b.y,
            self.z * b.x - self.x * b.z,
            self.x * b.y - self.y * b.x,
        )
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
struct Quat {
    w: f32,
    v: Vec3,
}

#[cube]
impl Quat {
    fn new(w: f32, v: Vec3) -> Self {
        Quat { w, v }
    }

    fn zero() -> Self {
        Quat::new(0.0, Vec3::zero())
    }

    fn load(input: &[f32], i: usize) -> Self {
        Quat::new(input[i], Vec3::load(input, i + 1))
    }

    fn store(self, output: &mut [f32], i: usize) {
        output[i] = self.w;
        self.v.store(output, i + 1);
    }

    fn add(self, b: Self) -> Self {
        Quat::new(self.w + b.w, self.v.add(b.v))
    }

    fn sub(self, b: Self) -> Self {
        Quat::new(self.w - b.w, self.v.sub(b.v))
    }

    fn mul(self, b: Self) -> Self {
        Quat::new(
            self.w * b.w - self.v.dot(b.v),
            b.v.scale(self.w)
                .add(self.v.scale(b.w))
                .add(self.v.cross(b.v)),
        )
    }

    fn div(self, s: f32) -> Self {
        Quat::new(self.w / s, self.v.div(s))
    }

    fn dot(self, b: Self) -> f32 {
        self.w * b.w + self.v.dot(b.v)
    }

    fn conjugate(self) -> Self {
        Quat::new(self.w, self.v.scale(-1.0))
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
struct DualVec3 {
    value: Vec3,
    deriv: Vec3,
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
struct DualQuat {
    value: Quat,
    deriv: Quat,
}

#[cube]
impl DualQuat {
    fn mul(self, b: Self) -> Self {
        DualQuat {
            value: self.value.mul(b.value),
            deriv: self.deriv.mul(b.value).add(self.value.mul(b.deriv)),
        }
    }

    fn conjugate(self) -> Self {
        DualQuat {
            value: self.value.conjugate(),
            deriv: self.deriv.conjugate(),
        }
    }

    fn rotate(self, v: DualVec3) -> DualVec3 {
        let u = self.value.v;
        let du = self.deriv.v;
        let t = u.cross(v.value).scale(2.0);
        let dt = du.cross(v.value).add(u.cross(v.deriv)).scale(2.0);
        DualVec3 {
            value: v.value.add(t.scale(self.value.w)).add(u.cross(t)),
            deriv: v
                .deriv
                .add(t.scale(self.deriv.w))
                .add(dt.scale(self.value.w))
                .add(du.cross(t))
                .add(u.cross(dt)),
        }
    }
}

#[cube]
fn along_axis(#[comptime] axis: usize, value: f32) -> Vec3 {
    if comptime![axis == 0] {
        Vec3::new(value, 0.0, 0.0)
    } else if comptime![axis == 1] {
        Vec3::new(0.0, value, 0.0)
    } else {
        Vec3::new(0.0, 0.0, value)
    }
}

#[cube]
fn joint(radians: f32, #[comptime] axis: usize, varying: bool) -> DualQuat {
    let half = radians * 0.5;
    let c = f32::cos(half);
    let s = f32::sin(half);
    let d = select::<f32>(varying, c * 0.5, 0.0);
    DualQuat {
        value: Quat::new(c, along_axis(axis, s)),
        deriv: Quat::new(
            select::<f32>(varying, s * -0.5_f32, 0.0),
            along_axis(axis, d),
        ),
    }
}

#[cube]
fn root_orientation(raw: Quat, seed: Quat) -> DualQuat {
    let len = f32::sqrt(raw.dot(raw));
    let denom = f32::max(len, 1e-20);
    let value = raw.div(denom);
    let projection = select(len >= 1e-20, value.dot(seed), 0.0);
    let projected = Quat::new(value.w * projection, value.v.scale(projection));
    DualQuat {
        value,
        deriv: seed.sub(projected).div(denom),
    }
}

#[cube]
fn anchor(
    q: &[f32],
    reference: &[f32],
    row: usize,
    offset: Vec3,
    col: usize,
    #[comptime] derivative: bool,
) -> (DualVec3, DualVec3, DualVec3) {
    let q_start = row * 36;
    let r_start = row * 13;
    let seed = Quat::new(
        select::<f32>(derivative && col == 3, 1.0, 0.0),
        Vec3::new(
            select::<f32>(derivative && col == 4, 1.0, 0.0),
            select::<f32>(derivative && col == 5, 1.0, 0.0),
            select::<f32>(derivative && col == 6, 1.0, 0.0),
        ),
    );
    let root = root_orientation(Quat::load(q, q_start + 3), seed);
    let waist = root.mul(joint(q[q_start + 19], 2usize, derivative && col == 19));
    let inverse_torso = waist
        .mul(
            joint(q[q_start + 20], 0usize, derivative && col == 20).mul(joint(
                q[q_start + 21],
                1usize,
                derivative && col == 21,
            )),
        )
        .conjugate();
    let loc = waist.rotate(DualVec3 {
        value: offset,
        deriv: Vec3::zero(),
    });
    let translation = Vec3::new(
        select::<f32>(derivative && col == 0, 1.0, 0.0),
        select::<f32>(derivative && col == 1, 1.0, 0.0),
        select::<f32>(derivative && col == 2, 1.0, 0.0),
    );
    let delta = DualVec3 {
        value: Vec3::load(reference, r_start).sub(Vec3::load(q, q_start).add(loc.value)),
        deriv: loc.deriv.scale(-1.0).sub(translation),
    };
    let position = inverse_torso.rotate(delta);
    let relative = inverse_torso.mul(DualQuat {
        value: Quat::load(reference, r_start + 3),
        deriv: Quat::zero(),
    });
    let x = relative.rotate(DualVec3 {
        value: Vec3::new(1.0, 0.0, 0.0),
        deriv: Vec3::zero(),
    });
    let y = relative.rotate(DualVec3 {
        value: Vec3::new(0.0, 1.0, 0.0),
        deriv: Vec3::zero(),
    });
    (position, x, y)
}

#[cube(launch)]
pub(super) fn anchor_forward(
    q: &[f32],
    reference: &[f32],
    output: &mut [f32],
    n: u32,
    offset_x: f32,
    offset_y: f32,
    offset_z: f32,
) {
    let row = ABSOLUTE_POS;
    if row < n as usize {
        let offset = Vec3::new(offset_x, offset_y, offset_z);
        let (p, x, y) = anchor(q, reference, row, offset, 0, false);
        p.value.store(output, row * 9);
        x.value.store(output, row * 9 + 3);
        y.value.store(output, row * 9 + 6);
    }
}

#[cube(launch)]
#[allow(
    clippy::too_many_arguments,
    clippy::manual_range_contains,
    reason = "CubeCL entry point with explicit bindings and scalar comparisons"
)]
pub(super) fn anchor_backward(
    q: &[f32],
    reference: &[f32],
    grad: &[f32],
    output: &mut [f32],
    offset_x: f32,
    offset_y: f32,
    offset_z: f32,
) {
    let row = CUBE_POS_X as usize;
    let col = UNIT_POS as usize;
    let offset = Vec3::new(offset_x, offset_y, offset_z);
    let mut g = 0.0;
    if col < 7 || (col >= 19 && col <= 21) {
        let (p, x, y) = anchor(q, reference, row, offset, col, true);
        let gp = Vec3::load(grad, row * 9);
        let gx = Vec3::load(grad, row * 9 + 3);
        let gy = Vec3::load(grad, row * 9 + 6);
        g = p.deriv.dot(gp) + x.deriv.dot(gx) + y.deriv.dot(gy);
    }
    output[row * 36 + col] = g;
    if col < 4 {
        output[row * 36 + 32 + col] = 0.0;
    }
}

#[cube(launch)]
pub(super) fn angle_forward(q: &[f32], r: &[f32], output: &mut [f32], n: u32) {
    let row = ABSOLUTE_POS;
    if row < n as usize {
        let e = Quat::load(q, row * 4).mul(Quat::load(r, row * 4).conjugate());
        let b = f32::sqrt(e.v.dot(e.v) + 1e-12);
        let theta = 2.0 * f32::atan2(b, f32::abs(e.w));
        output[row] = theta * theta;
    }
}

#[cube(launch)]
pub(super) fn angle_backward(
    q: &[f32],
    r: &[f32],
    grad: &[f32],
    dq: &mut [f32],
    dr: &mut [f32],
    n: u32,
) {
    let row = ABSOLUTE_POS;
    if row < n as usize {
        let q = Quat::load(q, row * 4);
        let r = Quat::load(r, row * 4);
        let e = q.mul(r.conjugate());
        let b = f32::sqrt(e.v.dot(e.v) + 1e-12);
        let a = f32::abs(e.w);
        let scale = grad[row] * 8.0 * f32::atan2(b, a) / (a * a + b * b);
        let w = scale * (-b) * select(e.w >= 0.0, 1.0, -1.0);
        let v = e.v.scale(scale * a / b);
        let x = Quat::new(
            w * r.w - v.dot(r.v),
            r.v.scale(w).add(v.scale(r.w)).sub(r.v.cross(v)),
        );
        let y = Quat::new(
            w * q.w + v.dot(q.v),
            q.v.scale(w).sub(v.scale(q.w)).sub(v.cross(q.v)),
        );
        x.store(dq, row * 4);
        y.store(dr, row * 4);
    }
}
