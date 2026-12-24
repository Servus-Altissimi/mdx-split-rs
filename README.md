# mdx-split-rs

Splits a song into the vocals and the instrumental in Rust, without Python.

It runs an MDX-Net model from [Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui) through ONNX Runtime. The model finds the vocals, and the instrumental is what is left of the song without them.

## Install

```toml
[dependencies]
mdx-split-rs = { git = "https://github.com/Servus-Altissimi/mdx-split-rs" }
```

The library is called `uvr`.

## Use

```sh
cargo run --release --example separate -- UVR-MDX-NET-Voc_FT.onnx song.wav
```

This writes `song-vocal.wav` and `song-instrumental.wav` next to the song.

```rust
use std::path::Path;

let separator = uvr::Separator::open(Path::new("UVR-MDX-NET-Voc_FT.onnx"))?;
let (vocal_left, vocal_right) = separator.vocal(&left, &right)?;
```

Both channels have to be at 44.1 kHz.

## Model

It is made for `UVR-MDX-NET-Voc_FT`. Other MDX-Net vocal models work when they have the same shape.

## Features

| Feature | |
|---|---|
| `engine` | ONNX Runtime, on by default. Without it you get only the STFT |
| `tensorrt`, `cuda`, `directml`, `coreml`, `nnapi`, `xnnpack` | Run on that accelerator when there is one |
