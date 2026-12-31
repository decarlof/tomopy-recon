# tomopy-recon

CLI for [tomopy](https://github.com/tomopy/tomopy) reconstruction of synchrotron
tomography data. Clean-break successor to
[tomopy-cli](https://github.com/tomography/tomopy-cli), rebuilt for easier
first-use and lighter maintenance.

**Status**: alpha, day-1 scaffold. Subcommands register and respond to `--help`
but have no reconstruction logic yet. Interfaces will change. Do not use for
production yet.

## Design principles

- **No hidden state**. The tool never silently mutates a config file between
  runs. Save/load configs explicitly with `--save-config` / `--config`.
- **Strict validation**. Unknown CLI flags and unknown YAML keys are errors by
  default. `--allow-unknown-keys` for a forward-compat escape.
- **Trust the H5**. APS DataExchange files already carry `num_angles`, `theta`,
  `flat`, `dark` and more — these become defaults automatically. Users only
  supply what the file doesn't know.
- **Parameter precedence** (highest wins):
  1. CLI flag
  2. `--config FILE` YAML
  3. H5 metadata (DataExchange schema)
  4. Tool default
- **Reproducibility**. Every run writes a sidecar YAML next to its output;
  passing that YAML back via `--config` gives you a bit-identical rerun.

## Install

```
git clone https://github.com/decarlof/tomopy-recon.git
cd tomopy-recon
conda create -n tomopy-recon python=3.11
conda activate tomopy-recon
pip install -e .
```

## Usage (planned)

```
tomopy recon --file-name scan.h5
tomopy find-center --file-name scan.h5
tomopy status --file-name scan.h5 --config my.yaml
```

## License

BSD-3-Clause (UChicago Argonne, LLC). See `LICENSE`.
