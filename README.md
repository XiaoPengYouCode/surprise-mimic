# NablaMimic Apple M5 policy and optimizer

This experiment reads the policy and critic losses together after the optimizer update and reuses normalized critic inputs across training epochs. The M5 BF16 matrix kernels handle partial output tiles in the policy network.

Build the Rust trainer on Apple Silicon.

```sh
cargo build --release --locked -p nabla-train --features fast-metal
```

See the main README for motion data setup and training commands. [Project README](https://github.com/XiaoPengYouCode/surprise-mimic/blob/main/README.md) · [Project site](https://xiaopengyoucode.github.io/surprise-mimic/)

The project records the benchmark conditions and measurements in JSON. [Benchmark data](site/nabla-results.json)

This port adapts [NablaMimic](https://github.com/sailab-ai/NablaMimic), [NablaPO](https://github.com/sailab-ai/NablaPO), and [NablaEngine](https://github.com/sailab-ai/NablaEngine). See [NOTICE](NOTICE) for upstream attribution.
