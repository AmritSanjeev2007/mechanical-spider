# mechanical-spider
A neural network that enables a spider to traverse any topology by providing the appropriate motor actions its appendeges must perform.

## Programs

```text
cargo run --release --bin walk              the real robot (design v4) in simulation: W A S D walk, Q E turn
cargo run --release --bin walk -- --check   the design's walking cases, measured
cargo run --release -- --train              trains the robot's planner network and replays each round's winner
cargo run --release -- --train --headless   the same without a window
cargo run --release -- --evaluate runs/<run>/policies/<policy>.bpk
                                            compares a trained planner with the plain walking code
cargo run --release --bin watch             watch the last trained planner walk from target to target
cargo run --release                         the viewer, with the original demo spider
cargo run --release -- --train --demo       trains the demo spider's end-to-end policy
cargo run --release --bin drive             drives the last policy trained that way
```

`walk` uses the walking controller alone, without a network. `--terrain flat|bumps|stairs|slope`
picks the ground. The robot comes from `../Design/spider_design_params_v4.json`, or from the copy in
`assets/` when that file is missing.

## Training

A planner network decides ten times a second how fast to walk, how high, in which gait and where
each foot lands; the walking controller does the rest. What is trained now is the *teacher*: it sees
the exact ground around the robot, which the real robot cannot. The *student*, which will learn to
act like it from the robot's own sensors and without a map, is not built yet.

Every episode draws new servo values (gains, friction, delay, dead band, strength and so on), because
the real ones are unknown until one leg has been tested. The ground is one of five kinds: bumps,
steps, gaps, blocks and slopes, each in eight levels. Everything is in `src/training/planner.rs`.

The first minute or two go into compiling the GPU programs. `--envs N` sets how many robots train at
once (2048), `--iterations N` ends the run. Each round's winner and policy are saved in
`runs/<run>/`.

`watch` takes `--ground bumps|steps|gaps|blocks|slope`, `--level 1` to `8`, `--seed N` for other ground of
the same kind, and `--plain` to see the plain walking code there instead. W A S D send the robot where
you want. On a laptop GPU it plays somewhat slower than real time.

Run the tests with `cargo test --release -- --test-threads=1`: they share one GPU, and side by side
they can run out of its memory.
