use cubecl::prelude::*;

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub(crate) struct Vec3 {
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) z: f32,
}

impl Assign for Vec3Expand {
    fn __expand_assign_method(&mut self, scope: &Scope, value: Self) {
        self.x.__expand_assign_method(scope, value.x);
        self.y.__expand_assign_method(scope, value.y);
        self.z.__expand_assign_method(scope, value.z);
    }
}

#[cube]
impl Vec3 {
    pub(crate) fn new(x: f32, y: f32, z: f32) -> Self {
        Vec3 { x, y, z }
    }

    pub(crate) fn zero() -> Self {
        Self::new(0.0, 0.0, 0.0)
    }

    pub(crate) fn load(data: &[f32], at: usize) -> Self {
        Self::new(data[at], data[at + 1], data[at + 2])
    }

    pub(crate) fn load_mut(data: &mut [f32], at: usize) -> Self {
        Self::new(data[at], data[at + 1], data[at + 2])
    }

    pub(crate) fn store(self, data: &mut [f32], at: usize) {
        data[at] = self.x;
        data[at + 1] = self.y;
        data[at + 2] = self.z;
    }

    pub(crate) fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }

    pub(crate) fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }

    pub(crate) fn scale(self, factor: f32) -> Self {
        Self::new(self.x * factor, self.y * factor, self.z * factor)
    }

    pub(crate) fn div(self, denominator: f32) -> Self {
        Self::new(
            self.x / denominator,
            self.y / denominator,
            self.z / denominator,
        )
    }

    pub(crate) fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    pub(crate) fn cross(self, rhs: Self) -> Self {
        Self::new(
            self.y * rhs.z - self.z * rhs.y,
            self.z * rhs.x - self.x * rhs.z,
            self.x * rhs.y - self.y * rhs.x,
        )
    }

    pub(crate) fn cross_fma(self, rhs: Self) -> Self {
        Self::new(
            fma(self.y, rhs.z, -(self.z * rhs.y)),
            fma(self.z, rhs.x, -(self.x * rhs.z)),
            fma(self.x, rhs.y, -(self.y * rhs.x)),
        )
    }

    pub(crate) fn sum_plane(self) -> Self {
        let mut sum = self;
        #[unroll]
        for step in 0..5 {
            let offset = 16u32 >> step;
            sum.x += plane_shuffle_xor(sum.x, offset);
            sum.y += plane_shuffle_xor(sum.y, offset);
            sum.z += plane_shuffle_xor(sum.z, offset);
        }
        sum
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub(crate) struct Quat {
    pub(crate) w: f32,
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) z: f32,
}

impl Assign for QuatExpand {
    fn __expand_assign_method(&mut self, scope: &Scope, value: Self) {
        self.w.__expand_assign_method(scope, value.w);
        self.x.__expand_assign_method(scope, value.x);
        self.y.__expand_assign_method(scope, value.y);
        self.z.__expand_assign_method(scope, value.z);
    }
}

#[cube]
impl Quat {
    pub(crate) fn new(w: f32, x: f32, y: f32, z: f32) -> Self {
        Quat { w, x, y, z }
    }

    pub(crate) fn identity() -> Self {
        Self::new(1.0, 0.0, 0.0, 0.0)
    }

    pub(crate) fn from_vector(w: f32, vector: Vec3) -> Self {
        Self::new(w, vector.x, vector.y, vector.z)
    }

    pub(crate) fn vector(self) -> Vec3 {
        Vec3::new(self.x, self.y, self.z)
    }

    pub(crate) fn load(data: &[f32], at: usize) -> Self {
        Self::new(data[at], data[at + 1], data[at + 2], data[at + 3])
    }

    pub(crate) fn load_mut(data: &mut [f32], at: usize) -> Self {
        Self::new(data[at], data[at + 1], data[at + 2], data[at + 3])
    }

    pub(crate) fn store(self, data: &mut [f32], at: usize) {
        data[at] = self.w;
        data[at + 1] = self.x;
        data[at + 2] = self.y;
        data[at + 3] = self.z;
    }

    pub(crate) fn normalized(self) -> Self {
        let norm_sq = fma(
            self.z,
            self.z,
            fma(self.y, self.y, fma(self.w, self.w, self.x * self.x)),
        );
        self.scale(norm_sq.sqrt().recip())
    }

    pub(crate) fn conjugate(self) -> Self {
        Self::new(self.w, -self.x, -self.y, -self.z)
    }

    pub(crate) fn add(self, rhs: Self) -> Self {
        Self::new(
            self.w + rhs.w,
            self.x + rhs.x,
            self.y + rhs.y,
            self.z + rhs.z,
        )
    }

    pub(crate) fn sub(self, rhs: Self) -> Self {
        Self::new(
            self.w - rhs.w,
            self.x - rhs.x,
            self.y - rhs.y,
            self.z - rhs.z,
        )
    }

    pub(crate) fn scale(self, factor: f32) -> Self {
        Self::new(
            self.w * factor,
            self.x * factor,
            self.y * factor,
            self.z * factor,
        )
    }

    pub(crate) fn div(self, denominator: f32) -> Self {
        Self::new(
            self.w / denominator,
            self.x / denominator,
            self.y / denominator,
            self.z / denominator,
        )
    }

    pub(crate) fn dot(self, rhs: Self) -> f32 {
        self.w * rhs.w + self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    pub(crate) fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
            self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
        )
    }

    pub(crate) fn mul_fma(self, rhs: Self) -> Self {
        Self::new(
            fma(
                -self.z,
                rhs.z,
                fma(-self.y, rhs.y, fma(self.w, rhs.w, -(self.x * rhs.x))),
            ),
            fma(
                -self.z,
                rhs.y,
                fma(self.y, rhs.z, fma(self.w, rhs.x, self.x * rhs.w)),
            ),
            fma(
                self.z,
                rhs.x,
                fma(self.y, rhs.w, fma(self.w, rhs.y, -(self.x * rhs.z))),
            ),
            fma(
                self.z,
                rhs.w,
                fma(-self.y, rhs.x, fma(self.w, rhs.z, self.x * rhs.y)),
            ),
        )
    }

    pub(crate) fn rotate(self, v: Vec3) -> Vec3 {
        let t = self.vector().cross(v).scale(2.0);
        Vec3::new(
            v.x + self.w * t.x + self.y * t.z - self.z * t.y,
            v.y + self.w * t.y + self.z * t.x - self.x * t.z,
            v.z + self.w * t.z + self.x * t.y - self.y * t.x,
        )
    }

    pub(crate) fn rotate_fma(self, v: Vec3) -> Vec3 {
        let t = self.vector().cross_fma(v).scale(2.0);
        Vec3::new(
            fma(-self.z, t.y, fma(self.y, t.z, fma(self.w, t.x, v.x))),
            fma(-self.x, t.z, fma(self.z, t.x, fma(self.w, t.y, v.y))),
            fma(-self.y, t.x, fma(self.x, t.y, fma(self.w, t.z, v.z))),
        )
    }

    pub(crate) fn tangent_cotangent(self, grad: Self) -> Vec3 {
        Vec3::new(
            -grad.w * self.x + grad.x * self.w - grad.y * self.z + grad.z * self.y,
            -grad.w * self.y + grad.x * self.z + grad.y * self.w - grad.z * self.x,
            -grad.w * self.z - grad.x * self.y + grad.y * self.x + grad.z * self.w,
        )
        .scale(0.5)
    }
}
