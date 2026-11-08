//! Terrains given by a formula: exact, and cheap to query.

use glam::{Vec2, Vec3};

use super::Terrain;

/// A flat, level floor at `height`. The default floor is at z = 0.
#[derive(Debug, Clone, Copy, Default)]
pub struct FlatGround {
    pub height: f32,
}

impl Terrain for FlatGround {
    fn height(&self, _x: f32, _y: f32) -> f32 {
        self.height
    }

    fn normal(&self, _x: f32, _y: f32) -> Vec3 {
        Vec3::Z
    }
}

/// A plane through height `height` at the origin, rising along `uphill`
/// (a unit direction in the XY plane) at `angle` radians above level.
#[derive(Debug, Clone, Copy)]
pub struct Slope {
    pub height: f32,
    pub uphill: Vec2,
    pub angle: f32,
}

impl Terrain for Slope {
    fn height(&self, x: f32, y: f32) -> f32 {
        self.height + self.angle.tan() * self.uphill.dot(Vec2::new(x, y))
    }

    fn normal(&self, _x: f32, _y: f32) -> Vec3 {
        let gradient = self.angle.tan() * self.uphill;
        Vec3::new(-gradient.x, -gradient.y, 1.0).normalize()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slope_normal_leans_downhill() {
        let ramp = Slope { height: 0.0, uphill: Vec2::X, angle: std::f32::consts::FRAC_PI_4 };
        assert!((ramp.height(1.0, 5.0) - 1.0).abs() < 1e-5);
        let expected = Vec3::new(-1.0, 0.0, 1.0).normalize();
        assert!(ramp.normal(0.0, 0.0).abs_diff_eq(expected, 1e-5));
        // The default (finite-difference) normal agrees with the exact one.
        struct Numeric(Slope);
        impl Terrain for Numeric {
            fn height(&self, x: f32, y: f32) -> f32 {
                self.0.height(x, y)
            }
        }
        assert!(Numeric(ramp).normal(0.3, 0.2).abs_diff_eq(expected, 1e-3));
    }
}
