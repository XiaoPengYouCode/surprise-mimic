---
trigger: model_decision
description: Preferred rollout recording and studio video rendering style for surprise-mimic (full-clip --follow playback, 1.5-2.0s live-physics tail without static frame freezing, studio ghost+actual overlay).
---

# Rollout Video Style (`surprise-mimic`)

When recording and rendering **any** policy rollout video in this repository — whether the rollout **succeeds or fails** — follow these conventions:

1. **Full clip playback, never cut early**: Always run `xtask record --follow` so the simulation runs through the entire reference clip (`0 .. clip.frames`) regardless of whether the robot succeeds or falls early.
2. **1.5–2.0 s live-physics tail after every clip (no static freeze)**: Before recording, pad each 30 Hz input CSV with 45–60 frames (1.5–2.0 s, default 2.0 s = 60 frames) repeating the final reference pose, then run `xtask record --follow`. This lets `ForestEngine` and the policy keep advancing in real physics for 1.5–2.0 s after every motion finishes — showing either clean balance/stabilization on success or full natural tumbling/settling on failure. Never fake a pause by duplicating/freezing the last rendered frame.
3. **Verify raw clip endings**: When checking whether a robot stabilized at the end of a clip, inspect the raw reference trajectory's final `z`, uprightness (`1 - 2*(qx^2 + qy^2)`), and residual speed so raw crouch/moving endings are not mistaken for truncation.
4. **Studio rendering format**:
   - Render with `../surprise-mimic-render` (`target/release/surprise-mimic-render`) at `1920x1080`, `25 fps`, `--auto-frame`, `height=0.75..0.82`, `zoom=300..310`.
   - Keep the clean studio overlay: transparent blue reference ghost + solid silver physical robot, no text boxes.
   - Encode with `ffmpeg` (`libx264`, `-preset fast`, `-crf 18`, `yuv420p`, `bt709`, `-movflags +faststart`).
   - Save individual per-clip `.mp4` files and a concatenated showcase `.mp4`, and visually inspect representative frames before reporting completion.
