#!/bin/bash
# The forecast computed inside QEMU (not the PC build), one float per line, for the test_*.py scripts.
# Only the cells that run (O) in Table 6, linked with the 64 KB of the board (a larger link puts the stack off the board's SRAM).
#   bash deployment/qemu/test/run_qemu_output.sh OUT_DIR      -> OUT_DIR/<model>_<data>.txt
HERE="$(cd "$(dirname "$0")/.." && pwd)"
OUT=${1:?OUT_DIR}; mkdir -p $OUT
CFLAGS="-mcpu=cortex-m3 -mthumb -O2 -Wall -ffunction-sections -fdata-sections -DPRINT_OUTPUT"
LDFLAGS="-nostartfiles -specs=nosys.specs -Wl,--gc-sections"
for mc in ${CELLS:-feather_etth1 sparsetsf_etth1 sparsetsf_weather fits_etth1 dipe_etth1}; do
  m=${mc%_*}; c=${mc#*_}
  B=$OUT/build_$mc; mkdir -p $B
  cp $HERE/models/$m/config_$c.h $B/config.h
  arm-none-eabi-gcc $CFLAGS -I$B -I$HERE/models/$m $LDFLAGS -T $HERE/common/linker.ld -o $B/fw.elf \
    $HERE/common/startup.c $HERE/models/$m/main.c $HERE/models/$m/$m.c 2> $B/build.log || { echo "$mc: build failed"; continue; }
  qemu-system-arm -machine lm3s6965evb -cpu cortex-m3 -nographic -kernel $B/fw.elf > $B/qemu.out 2>&1 < /dev/null &
  q=$!
  for i in $(seq 240); do grep -q "SUCCESS" $B/qemu.out && break; sleep 0.5; done
  kill $q 2>/dev/null; wait $q 2>/dev/null
  tr -d '\r' < $B/qemu.out | sed -n '/^\[Output\]/,/^=====/p' | grep -E '^[0-9]+$' \
    | python3 -c 'import sys, struct; [print("%.9g" % struct.unpack("<f", struct.pack("<I", int(l)))[0]) for l in sys.stdin]' \
    > $OUT/$mc.txt
  echo "$mc: $(wc -l < $OUT/$mc.txt) values"
done
