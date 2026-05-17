# Conditional VAE Date Generator

PyTorch conditional VAE for generating dates that satisfy:

- weekday token, e.g. `[THU]`
- month token, e.g. `[NOV]`
- leap-year token, `[True]` or `[False]`
- decade token, e.g. `[217]`

The supported date range is `1-1-1800` through `31-12-2200`.

## Local Usage

Install dependencies in the Python environment you want to train with:

```powershell
pip install -r requirements.txt
```

Run tests:

```powershell
pytest -q
```

Run a small CPU smoke train:

```powershell
python -m src.train --epochs 1 --batch-size 64 --max-rows 2048 --output-dir outputs_smoke
```

Train on the full local dataset:

```powershell
python -m src.train --data-path data.txt --epochs 40 --batch-size 512 --output-dir outputs
```

Generate dates from a trained checkpoint:

```powershell
python -m src.generate --checkpoint outputs/cvae_date_generator.pt --weekday THU --month NOV --leap False --decade 217 --num-samples 5
```

By default generation is strict: the CVAE proposes candidates, the wrapper validates all four conditions, and deterministic fallback is used only if sampling fails.

The current training objective includes weekday-aware losses:

- an auxiliary weekday head trained from the weekday condition
- a differentiable top-k calendar consistency loss from predicted day/month/year probabilities

## Local UI

After downloading Kaggle outputs, start the browser UI:

```powershell
python -m ui.server
```

Then open:

```text
http://127.0.0.1:7860
```

The UI loads `kaggle/output/cvae_date_generator.pt`, lets you pick weekday/month/leap/decade, and shows generated dates with attempt and fallback status.

## Kaggle

Your Kaggle CLI is configured for username `hossamamir`.

Upload or version the private dataset:

```powershell
kaggle\push_dataset.bat
```

Push the private script kernel:

```powershell
kaggle\push_kernel.bat
```

Check the kernel status:

```powershell
kaggle\check_kernel_status.bat
```

The Kaggle script reads:

```text
/kaggle/input/cvae-date-data/data.txt
```

and writes these files under `/kaggle/working`:

- `cvae_date_generator.pt`
- `metrics.json`
- `sample_generations.json`

You can override Kaggle training basics with environment variables inside the script settings:

- `EPOCHS`
- `BATCH_SIZE`
- `LATENT_DIM`
- `WEEKDAY_WEIGHT`
- `CONSISTENCY_WEIGHT`
