# NablaMimic Reference window encoder

This experiment encodes distinct continuation and reset reference frames once per rollout window. The policy decoder still reads each robot's state at every control step.

Build the Rust trainer on Apple Silicon.

```sh
cargo build --release --locked -p nabla-train --features fast-metal,window-encoder
```

See the main README for motion data setup and training commands. [Project README](https://github.com/XiaoPengYouCode/surprise-mimic/blob/main/README.md) · [Project site](https://xiaopengyoucode.github.io/surprise-mimic/)

The project records the benchmark conditions and measurements in JSON. [Benchmark data](site/nabla-results.json)

This port adapts [NablaMimic](https://github.com/sailab-ai/NablaMimic), [NablaPO](https://github.com/sailab-ai/NablaPO), and [NablaEngine](https://github.com/sailab-ai/NablaEngine). See [NOTICE](NOTICE) for upstream attribution.
