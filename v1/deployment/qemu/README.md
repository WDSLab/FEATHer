# deployment/qemu: RAM budget check (fits / does not fit)

Board: `lm3s6965evb` emulated by QEMU (ARM Cortex-M3, 256 KB flash, 64 KB SRAM); not a physical board.

## What is checked
- One float32 C port per model. Weights sit in RAM (random values); every intermediate tensor has its own static
  array (no memory reuse).
- RAM budget (16, 32, 64 KB) = the length of the SRAM region in the linker script; static data must fit, and the stack uses what remains.
- O = links and runs to `SUCCESS` under QEMU; X = does not link or does not finish.
- Accuracy, time and power are not measured (random weights, emulation).

## Files
```
common/           linker.ld (64K; run_all.sh rewrites the length per budget), startup.c, common.h (UART, math)
models/feather    FEATHer (the forward of baselines/FEATHer/FEATHer.py; test/test_feather.py)
models/sparsetsf  SparseTSF, MLP variant (test/test_ports.py)
models/fits       FITS (test/test_ports.py)
models/dipe       DiPE-Linear (the forward of the official model; test/test_dipe.py)
models/{dlinear,tqnet}   not checked against PyTorch; their weights alone exceed 64 KB, so the verdict is X either way
run_all.sh        builds and runs everything -> CSV (model, data, ram_bytes = data + bss,
                  total_bytes = weights + working memory printed by the port, budget_kb, verdict)
test/             C port = PyTorch (same weights and input, difference below 5e-7)
```
- `models/<m>/config_{etth1,weather}.h` = the model size on that dataset (L = H = 96).
- PatchTST, iTransformer, TimeMixer and MDMLP-EIA have no port: their weights alone exceed 64 KB.

## Run (WSL or Linux: arm-none-eabi-gcc, qemu-system-arm)
```bash
bash deployment/qemu/run_all.sh > table6.csv          # builds in /tmp/feather_v1_qemu
```
