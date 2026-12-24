# Notes for agents

- The code has no comments. Keep it that way.
- It has to build without the `engine` feature too.
- No model file belongs in the repository.

Before you are done:

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo test --no-default-features
```
