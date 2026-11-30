mod app;
mod bench;
mod cli;

use anyhow::Result;
use clap::Parser;
use narc_bake::load_or_bake;
use narc_core::{CacheConfig, I18n, Locale};

use crate::cli::CliArgs;

fn main() -> Result<()> {
    let args = CliArgs::parse();
    let i18n = I18n::new(Locale::from_code(&args.lang));
    let (width, height) = args.parsed_resolution(&i18n)?;
    let pillar_count = args.clamped_pillars();

    let cache_cfg = CacheConfig::default();
    println!("{}", i18n.t("log.cache_baking"));
    let (bundle, cache_path, loaded_from_disk, elapsed_ms) =
        load_or_bake(&cache_cfg, &args.cache_dir)?;

    let log_key = if loaded_from_disk {
        "log.cache_loaded"
    } else {
        "log.cache_baked"
    };
    println!(
        "{}",
        i18n.t_fmt(
            log_key,
            &[
                ("path", cache_path.display().to_string()),
                ("ms", format!("{:.1}", elapsed_ms)),
            ]
        )
    );

    if args.bench {
        bench::run_benchmark(
            &bundle,
            width,
            height,
            args.frames,
            pillar_count,
            &args.output,
            args.csv.as_deref(),
            &i18n,
        )?;
    } else {
        app::run_interactive(bundle, i18n, width, height, pillar_count)?;
    }

    Ok(())
}
