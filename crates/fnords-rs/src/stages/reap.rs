use crate::stage::{Context, Plan, Stage};
use anyhow::{bail, Result};
use serde_json::Value;
#[derive(Default)]
pub struct Reap;
impl Stage for Reap {
    fn run(&self, _ctx: &mut Context, _plan: &Plan) -> Result<Value> { bail!("todo") }
}
