use std::path::PathBuf;

use anyhow::{anyhow, Result};
use clap::Parser;
use narc_core::{I18n, DEFAULT_PILLARS, MAX_PILLARS, MIN_PILLARS};

#[derive(Parser, Debug, Clone)]
#[command(
    name = "narc-rc",
    about = "NARC-RC: Neural Adaptive Rendering Cache with Radiance Cascades"
)]
pub struct CliArgs {
    /// Run automated headless benchmark across Reference, Uniform, and NARC-RC modes
    #[arg(long, default_value_t = false)]
    pub bench: bool,

    /// Number of benchmark frames per render mode
    #[arg(long, default_value_t = 200)]
    pub frames: usize,

    /// Render resolution formatted as WxH (e.g. 1920x1080)
    #[arg(long)]
    pub resolution: Option<String>,

    /// Number of instanced pillars (256..=1024)
    #[arg(long, default_value_t = DEFAULT_PILLARS)]
    pub pillars: u32,

    /// JSON benchmark output path
    #[arg(long, default_value = "results/bench_macos.json")]
    pub output: PathBuf,

    /// Optional CSV benchmark output path
    #[arg(long)]
    pub csv: Option<PathBuf>,

    /// UI and output language (fr or en)
    #[arg(long, default_value = "fr")]
    pub lang: String,

    /// Directory for persisted offline baked cache
    #[arg(long, default_value = "cache")]
    pub cache_dir: PathBuf,
}

impl CliArgs {
    pub fn parsed_resolution(&self, i18n: &I18n) -> Result<(u32, u32)> {
        let default_res = if self.bench { (1920, 1080) } else { (1280, 800) };
        let Some(ref raw) = self.resolution else {
            return Ok(default_res);
        };
        let parts: Vec<&str> = raw.split(|c| c == 'x' || c == 'X').collect();
        if parts.len() != 2 {
            return Err(anyhow!(
                "{}",
                i18n.t_fmt("error.invalid_resolution", &[("input", raw.clone())])
            ));
        }
        let w: u32 = parts[0].trim().parse().map_err(|_| {
            anyhow!(
                "{}",
                i18n.t_fmt("error.invalid_resolution", &[("input", raw.clone())])
            )
        })?;
        let h: u32 = parts[1].trim().parse().map_err(|_| {
            anyhow!(
                "{}",
                i18n.t_fmt("error.invalid_resolution", &[("input", raw.clone())])
            )
        })?;
        if w < 64 || h < 64 || w > 7680 || h > 4320 {
            return Err(anyhow!(
                "{}",
                i18n.t_fmt("error.invalid_resolution", &[("input", raw.clone())])
            ));
        }
        Ok((w, h))
    }

    pub fn clamped_pillars(&self) -> u32 {
        self.pillars.clamp(MIN_PILLARS, MAX_PILLARS)
    }
}
