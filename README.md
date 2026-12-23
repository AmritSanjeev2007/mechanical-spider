# mechanical-spider
A neural network that enables a spider to traverse any topology by providing the appropriate motor actions its appendeges must perform.

## Programs

```text
cargo run --release --bin walk              the real robot (design v3) in simulation: W A S D walk, Q E turn
cargo run --release --bin walk -- --check   the design's walking cases, measured
cargo run --release                         the viewer, with the original demo spider
cargo run --release -- --train              trains the demo spider's end-to-end policy
cargo run --release --bin drive             drives the last policy trained that way
```

`walk` uses the walking controller alone, without a network. `--terrain flat|bumps|stairs|slope`
picks the ground. The robot comes from `../Design/spider_design_params.json`, or from the copy in
`assets/` when that file is missing.

Training the planner network on top of the walking controller is not built yet; `--train` still
trains the demo spider.

Run the tests with `cargo test --release -- --test-threads=1`: they share one GPU, and side by side
they can run out of its memory.
