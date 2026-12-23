//! The servo model: Level 1 of `network/hierarchy-and-actuators.typ` §5.
//!
//! A hobby servo is a DC motor behind a gearbox, with a position loop in its
//! firmware. Every sub-step, for a target `θ*` that arrives `T_d` late:
//!
//! ```text
//! e  = θ*(t − T_d) − θ                        (0 inside the dead band)
//! d  = clamp(K_P e − K_D θ̇, ±d_max)           duty cycle of the motor's PWM
//! τₘ = τ_stall (V / 12) d − b_emf θ̇           the torque–speed line
//! τ  = τₘ − τ_c sat(θ̇ / ω_c)                  what is left after the gears' friction
//! ```
//!
//! and the rotor's inertia, seen through the gears, is added to the joint's
//! diagonal entry of the mass matrix. So the servo is weaker the faster it
//! turns, and a joint that moves lags its target, as on the robot.

/// The STS3215's parameters, at the output shaft.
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
    /// Duty per rad of error for each unit of the servo's P register. From
    /// the identified STS3215 model of Rhoban's BAM library (0.166 × 1.044):
    /// <https://github.com/Rhoban/bam/tree/main/bam/params/feetech_sts3215_12V>.
    pub const DUTY_PER_P: f32 = 0.1733;

    /// Speed below which the gears' friction fades to zero, in rad/s.
    pub const FRICTION_SPEED: f32 = 0.05;

    /// The 12 V STS3215 with the given datasheet values.
    ///
    /// What the datasheet leaves out (rotor inertia, friction, delay, gain)
    /// comes from the same BAM model, measured on a 12 V STS3215. That model
    /// also measured about twice the datasheet's stall torque; the datasheet
    /// value is kept, to stay on the safe side. All of it is to be replaced
    /// by a bench test of the real servos.
    pub fn sts3215(stall_torque: f32, no_load_speed: f32, rated_torque: f32, voltage: f32) -> Self {
        Self {
            stall_torque,
            no_load_speed,
            rated_torque,
            nominal_voltage: 12.0,
            voltage,
            kp: 64.0 * Self::DUTY_PER_P,
            kd: 0.0,
            max_duty: 0.97,
            dead_band: 0.0015,
            friction: 0.1,
            armature: 0.028,
            delay: 0.004,
        }
    }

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
        let full = ServoModel::sts3215(2.94, 4.72, 0.98, 12.0);
        let low = ServoModel { voltage: 10.5, ..full };
        assert!((low.stall() / full.stall() - 0.875).abs() < 1e-6);
        assert!((low.top_speed() / full.top_speed() - 0.875).abs() < 1e-6);
        assert!((low.stall() / low.top_speed() - full.back_emf()).abs() < 1e-5);
    }
}
