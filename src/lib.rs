//! The mechanical spider: its body and GPU physics, the real robot's design
//! and walking controller, terrains, the training of its walking policy, and
//! the OpenGL display. The programs are
//! `src/main.rs` (the viewer and `--train`) and `src/bin/*`.

pub mod display;
// The spider and the GPU solver; the display uses part of it, the tests the rest.
#[allow(dead_code, unused_imports)]
pub mod gpu_physics;
pub mod robot;
#[allow(dead_code, unused_imports)]
pub mod terrain;
#[allow(dead_code, unused_imports)]
pub mod training;
pub mod walking;
