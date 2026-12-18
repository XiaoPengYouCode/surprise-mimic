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

    fn load(input: &[f32], i: usize) -> Self {
        Quat::new(input[i], Vec3::load(input, i + 1))
    }

    fn store(self, output: &mut [f32], i: usize) {
        output[i] = self.w;
        self.v.store(output, i + 1);
    }

    fn mul(self, b: Self) -> Self {
        Quat::new(
            self.w * b.w - self.v.dot(b.v),
            b.v.scale(self.w)
                .add(self.v.scale(b.w))
                .add(self.v.cross(b.v)),
        )
    }

    fn conjugate(self) -> Self {
        Quat::new(self.w, self.v.scale(-1.0))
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

#[cube(launch)]
pub(super) fn gather_goal_i32(
    goal_lib: &[f32],
    clip_end: &[i32],
    frames: &[i32],
    output: &mut [f32],
    channels: u32,
    horizon: u32,
    stride: u32,
) {
    let w = CUBE_POS_X as usize;
    let f0 = frames[w];
    let end = clip_end[f0 as usize];
    let ch = channels as usize;
    let total = (horizon * channels) as usize;
    let out_base = w * total;
    let mut idx = UNIT_POS as usize;
    while idx < total {
        let k = idx / ch;
        let c = idx - k * ch;
        let raw = f0 + (k as u32 * stride) as i32;
        let clamped = select(raw < end, raw, end);
        output[out_base + idx] = goal_lib[clamped as usize * ch + c];
        idx += 256;
    }
}
