//! The networks of `network/training.typ` §2: a convolutional encoder for
//! the height scan, an actor that chooses actions, and a critic that judges
//! states.
//!
//! ```text
//! scan ─► conv 8×8/4 ─► conv 4×4/2 ─► conv 3×3/2 ─► linear ─► 128 terrain features ┐
//! body and task values (94) ────────────────────────────────────────────────────────┴► MLP ─► 24 action means (actor)
//!                                                                                       └► 1 value (critic)
//! ```
//!
//! The first convolution has stride 4 so that a large batch of 127 × 127
//! scans fits in GPU memory during the update.

use burn::module::Param;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::relu;

/// Sizes of the networks.
#[derive(Config, Debug)]
pub struct ModelConfig {
    /// Length of the body-and-task observation.
    pub body: usize,
    /// Points along each side of the height scan.
    pub scan_side: usize,
    /// Number of actions (joint degrees of freedom).
    pub actions: usize,
    /// Terrain features the encoder produces.
    #[config(default = 128)]
    pub terrain_features: usize,
    /// Starting exploration spread σ, in action units.
    #[config(default = 0.5)]
    pub initial_std: f32,
}

impl ModelConfig {
    pub fn init(&self, device: &Device) -> ActorCritic {
        let log_std = Tensor::<1>::ones([self.actions], device) * self.initial_std.ln();
        ActorCritic {
            actor: Actor {
                encoder: ScanEncoder::new(self.scan_side, self.terrain_features, device),
                // Small last layer: the first policy's mean actions are near zero, so the spiders
                // start by standing and twitching rather than thrashing (goal.typ §3).
                body: Mlp::new(self.body + self.terrain_features, self.actions, device).with_small_output(device),
                log_std: Param::from_tensor(log_std),
            },
            critic: Critic {
                encoder: ScanEncoder::new(self.scan_side, self.terrain_features, device),
                body: Mlp::new(self.body + self.terrain_features, 1, device),
            },
        }
    }
}

/// Output size of a convolution without padding.
fn conv_out(size: usize, kernel: usize, stride: usize) -> usize {
    (size - kernel) / stride + 1
}

/// Height scan image `[batch, 1, side, side]` to terrain features `[batch, features]`.
#[derive(Module, Debug)]
pub struct ScanEncoder {
    conv1: Conv2d,
    conv2: Conv2d,
    conv3: Conv2d,
    output: Linear,
}

impl ScanEncoder {
    fn new(side: usize, features: usize, device: &Device) -> Self {
        assert!(side >= 31, "the scan needs at least 31 points a side for the encoder's convolutions");
        // The planner's 37 × 37 map starts with smaller windows, to see a foothold.
        let [(k1, d1), (k2, d2)] = if side < 64 { [(5, 2), (3, 2)] } else { [(8, 4), (4, 2)] };
        let s1 = conv_out(side, k1, d1);
        let s2 = conv_out(s1, k2, d2);
        let s3 = conv_out(s2, 3, 2);
        Self {
            conv1: Conv2dConfig::new([1, 16], [k1, k1]).with_stride([d1, d1]).init(device),
            conv2: Conv2dConfig::new([16, 32], [k2, k2]).with_stride([d2, d2]).init(device),
            conv3: Conv2dConfig::new([32, 64], [3, 3]).with_stride([2, 2]).init(device),
            output: LinearConfig::new(64 * s3 * s3, features).init(device),
        }
    }

    fn forward(&self, scan: Tensor<4>) -> Tensor<2> {
        let x = relu(self.conv1.forward(scan));
        let x = relu(self.conv2.forward(x));
        let x = relu(self.conv3.forward(x));
        let [batch, c, h, w] = x.dims();
        relu(self.output.forward(x.reshape([batch, c * h * w])))
    }
}

/// Three hidden layers (256, 256, 128) with ReLU.
#[derive(Module, Debug)]
pub struct Mlp {
    layer1: Linear,
    layer2: Linear,
    layer3: Linear,
    output: Linear,
}

impl Mlp {
    fn new(input: usize, output: usize, device: &Device) -> Self {
        Self {
            layer1: LinearConfig::new(input, 256).init(device),
            layer2: LinearConfig::new(256, 256).init(device),
            layer3: LinearConfig::new(256, 128).init(device),
            output: LinearConfig::new(128, output).init(device),
        }
    }

    /// Replaces the output layer with one whose weights start near zero.
    fn with_small_output(mut self, device: &Device) -> Self {
        let [input, output] = self.output.weight.dims();
        self.output = LinearConfig::new(input, output)
            .with_initializer(Initializer::Normal { mean: 0.0, std: 0.01 })
            .init(device);
        self
    }

    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let x = relu(self.layer1.forward(x));
        let x = relu(self.layer2.forward(x));
        let x = relu(self.layer3.forward(x));
        self.output.forward(x)
    }
}

/// Observation to mean actions, plus a learned exploration spread.
#[derive(Module, Debug)]
pub struct Actor {
    encoder: ScanEncoder,
    body: Mlp,
    /// `ln σ` per joint.
    log_std: Param<Tensor<1>>,
}

impl Actor {
    /// Mean actions `[batch, actions]` for body values `[batch, body]` and scans.
    pub fn forward(&self, body: Tensor<2>, scan: Tensor<4>) -> Tensor<2> {
        let terrain = self.encoder.forward(scan);
        self.body.forward(Tensor::cat(vec![body, terrain], 1))
    }

    pub fn log_std(&self) -> Tensor<1> {
        self.log_std.val()
    }
}

/// Observation to value.
#[derive(Module, Debug)]
pub struct Critic {
    encoder: ScanEncoder,
    body: Mlp,
}

impl Critic {
    /// Values `[batch]`.
    pub fn forward(&self, body: Tensor<2>, scan: Tensor<4>) -> Tensor<1> {
        let terrain = self.encoder.forward(scan);
        self.body.forward(Tensor::cat(vec![body, terrain], 1)).squeeze_dim(1)
    }
}

/// Both networks, trained together by one optimizer.
#[derive(Module, Debug)]
pub struct ActorCritic {
    pub actor: Actor,
    pub critic: Critic,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_for_the_planned_scan() {
        let device = Device::default();
        let model = ModelConfig::new(94, 127, 24).init(&device);
        let body = Tensor::<2>::zeros([3, 94], &device);
        let scan = Tensor::<4>::zeros([3, 1, 127, 127], &device);
        assert_eq!(model.actor.forward(body.clone(), scan.clone()).dims(), [3, 24]);
        assert_eq!(model.critic.forward(body, scan).dims(), [3]);
    }
}
