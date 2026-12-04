# NablaMimic CPU rollout prefetch

A CPU worker prepares the next policy inputs and sensor noise while Metal advances the Unitree G1 simulation. Run training on Apple Silicon with `fast-metal` to exercise this rollout.

Build the Rust trainer on Apple Silicon.

```sh
cargo build --release --locked -p nabla-train --features fast-metal
```

See the main README for motion data setup and training commands. [Project README](https://github.com/XiaoPengYouCode/surprise-mimic/blob/main/README.md) · [Project site](https://xiaopengyoucode.github.io/surprise-mimic/)

This port adapts [NablaMimic](https://github.com/sailab-ai/NablaMimic), [NablaPO](https://github.com/sailab-ai/NablaPO), and [NablaEngine](https://github.com/sailab-ai/NablaEngine). See [NOTICE](NOTICE) for upstream attribution.
