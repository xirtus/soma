//! Ask a local MLX teacher from `teachers.toml` and print its answers as a JSON list:
//! `mlx_teacher <teachers.toml> <name> <temperature> <samples> <prompt>...`.
//! Each prompt is asked `samples` times with seeds 0, 1, ... (what `distillery handbook --ask` does).

use fnords::distillery::py::{self, Py};
use fnords::distillery::teacher::{connect, load_teachers, Ask};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    anyhow::ensure!(a.len() >= 5, "usage: mlx_teacher <teachers.toml> <name> <temperature> <samples> <prompt>...");
    let spec = load_teachers(a[0].as_ref())?.remove(&a[1]).ok_or_else(|| anyhow::anyhow!("no teacher {}", a[1]))?;
    let (temperature, samples): (f64, u64) = (a[2].parse()?, a[3].parse()?);
    let mut teacher = connect(&spec)?;
    let mut out = Vec::new();
    for prompt in &a[4..] {
        for seed in 0..samples {
            out.push(Py::str(teacher.ask(prompt, Ask { system: "w7 w8", temperature, seed: Some(seed) })?));
        }
    }
    println!("{}", py::dumps(&Py::List(out), Default::default()));
    Ok(())
}
