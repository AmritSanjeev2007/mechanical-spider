//! The servo model: Level 1 of `network/hierarchy-and-actuators.typ` §5.
//!
//! A hobby servo is a DC motor behind a gearbox, with a position loop in its
//! firmware. Every sub-step, for a target `θ*` that arrives `T_d` late:
//!
//! ```text
//! e  = θ*(t − T_d) − θ                        (0 inside the dead band)
//! d  = clamp(K_P e − K_D θ̇, ±d_max)           duty cycle of the motor's PWM
//! τₘ = τ_stall (V / 6 V) d − b_emf θ̇           the torque–speed line
//! τ  = τₘ − τ_c sat(θ̇ / ω_c)                  what is left after the gears' friction
//! ```
//!
//! and the rotor's inertia, seen through the gears, is added to the joint's
//! diagonal entry of the mass matrix. So the servo is weaker the faster it
//! turns, and a joint that moves lags its target, as on the robot.

/// The servo's parameters, at the output shaft. All 24 joints of the robot
/// have a Feetech SCS0009 on a 6 V supply.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ServoModel {
    /// Stall torque at the nominal voltage, in N·m.
    pub stall_torque: f32,
    /// No-load speed at the nominal voltage, in rad/s.
    pub no_load_speed: f32,
    /// Rated (continuous) torque at the nominal voltage, in N·m.
    pub rated_torque: f32,
    /// Voltage those are given at.
    pub nominal_voltage: f32,
    /// Supply voltage now. Torque and speed scale with it.
    pub voltage: f32,
    /// Duty per rad of position error: the firmware's P gain, in physical units.
    pub kp: f32,
    /// Duty per rad/s of joint speed: the firmware's D gain.
    pub kd: f32,
    /// Largest duty the firmware applies.
    pub max_duty: f32,
    /// Position error the firmware ignores, in rad.
    pub dead_band: f32,
    /// Coulomb friction of the gears, in N·m.
    pub friction: f32,
    /// The rotor's inertia seen at the output, `N² J_rotor`, in kg·m².
    pub armature: f32,
    /// Time from sending a target to the servo acting on it, in s (at most two steps).
    pub delay: f32,
}

impl ServoModel {
    /// Voltage the datasheet values are given at.
    pub const NOMINAL_VOLTAGE: f32 = 6.0;

    /// Speed below which the gears' friction fades to zero, in rad/s.
    pub const FRICTION_SPEED: f32 = 0.05;

    /// The SCS0009 with the given datasheet values.
    ///
    /// What the datasheet leaves out (gain, damping, friction, rotor inertia,
    /// delay) is **assumed**, scaled from a measured STS3215, until the leg
    /// test replaces it. The same values are used in the MuJoCo simulation of
    /// the CAD model (`Simulation/robot.py`). Training randomises them widely.
    pub fn scs0009(stall_torque: f32, no_load_speed: f32, rated_torque: f32, voltage: f32) -> Self {
        Self {
            stall_torque,
            no_load_speed,
            rated_torque,
            nominal_voltage: Self::NOMINAL_VOLTAGE,
            voltage,
            kp: 11.0,
            // Without it a step overshoots by half, which a position servo does not do.
            kd: 0.20,
            max_duty: 1.0,
            // One step of the potentiometer: 300 deg / 1023.
            dead_band: 0.0051,
            friction: 0.010,
            armature: 0.0025,
            delay: 0.010,
        }
    }

    /// Current one servo draws at motor torque `torque`, in A: 0.11 A idle,
    /// then the datasheet's torque per ampere.
    pub const IDLE_CURRENT: f32 = 0.11;
    pub const TORQUE_PER_AMP: f32 = 0.2533;

    /// Stall torque at the present voltage, in N·m.
    pub fn stall(&self) -> f32 {
        self.stall_torque * self.voltage / self.nominal_voltage
    }

    /// Rated torque at the present voltage, in N·m.
    pub fn rated(&self) -> f32 {
        self.rated_torque * self.voltage / self.nominal_voltage
    }

    /// No-load speed at the present voltage, in rad/s.
    pub fn top_speed(&self) -> f32 {
        self.no_load_speed * self.voltage / self.nominal_voltage
    }

    /// Slope of the torque–speed line, in N·m·s/rad. Does not depend on the voltage.
    pub fn back_emf(&self) -> f32 {
        self.stall_torque / self.no_load_speed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voltage_scales_torque_and_speed_but_not_the_slope() {
        let full = ServoModel::scs0009(0.2256, 10.47, 0.0686, 6.0);
        let low = ServoModel { voltage: 5.25, ..full };
        assert!((low.stall() / full.stall() - 0.875).abs() < 1e-6);
        assert!((low.top_speed() / full.top_speed() - 0.875).abs() < 1e-6);
        assert!((low.stall() / low.top_speed() - full.back_emf()).abs() < 1e-5);
    }
}
