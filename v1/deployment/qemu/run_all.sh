#!/bin/bash
# Table 6: every port x {etth1, weather} x RAM budget {16, 32, 64} KB.
# The budget = LENGTH of the SRAM region in the linker script (static data must fit in it; the stack uses what remains).
# O = links and prints SUCCESS under QEMU (lm3s6965evb); X = does not link or does not finish.
#   bash deployment/qemu/run_all.sh > results.csv        (WSL: arm-none-eabi-gcc, qemu-system-arm; builds in /tmp)
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT=/tmp/feather_v1_qemu
CFLAGS="-mcpu=cortex-m3 -mthumb -O2 -Wall -ffunction-sections -fdata-sections"
LDFLAGS="-nostartfiles -specs=nosys.specs -Wl,--gc-sections"
echo "model,data,ram_bytes,total_bytes,budget_kb,verdict,reason"
for m in ${MODELS:-feather sparsetsf fits dlinear tqnet dipe}; do
  for c in etth1 weather; do
    B=$OUT/$m/$c; rm -rf $B; mkdir -p $B
    cp $HERE/models/$m/config_$c.h $B/config.h
    src="$HERE/common/startup.c $HERE/models/$m/main.c $HERE/models/$m/$m.c"
    sed 's/LENGTH = 64K/LENGTH = 4096K/' $HERE/common/linker.ld > $B/big.ld          # only to read the size
    arm-none-eabi-gcc $CFLAGS -I$B -I$HERE/models/$m $LDFLAGS -T $B/big.ld -o $B/big.elf $src 2> $B/big.log
    ram=$(arm-none-eabi-size $B/big.elf 2>/dev/null | tail -1 | awk '{print $2 + $3}')   # empty = flash too small as well
    total=""
    for k in 16 32 64; do
      sed "s/LENGTH = 64K/LENGTH = ${k}K/" $HERE/common/linker.ld > $B/$k.ld
      if arm-none-eabi-gcc $CFLAGS -I$B -I$HERE/models/$m $LDFLAGS -T $B/$k.ld -o $B/$k.elf $src 2> $B/$k.log; then
        # the firmware never exits: stop QEMU as soon as SUCCESS is printed, or after 120 s
        qemu-system-arm -machine lm3s6965evb -cpu cortex-m3 -nographic -kernel $B/$k.elf > $B/$k.out 2>&1 < /dev/null &
        q=$!
        for i in $(seq 240); do grep -q "SUCCESS" $B/$k.out && break; sleep 0.5; done
        kill $q 2>/dev/null; wait $q 2>/dev/null
        log=$(tr -d '\r' < $B/$k.out)
        t=$(echo "$log" | grep "Total:" | grep -o '[0-9]*'); [ -n "$t" ] && total=$t
        if echo "$log" | grep -q "SUCCESS"; then v=O; r=ran; else v=X; r="no SUCCESS under QEMU"; fi
      else
        v=X; r="does not link: $(grep -o 'overflowed by [0-9]* bytes' $B/$k.log | head -1)"
      fi
      echo "$m,$c,$ram,$total,$k,$v,$r"
    done
  done
done
