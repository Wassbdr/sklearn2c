# Tutorial firmware for QEMU mps2 boards. See docs/tutorial.md.
#   make              build for Cortex-M4F
#   make CORE=m0plus  or CORE=m7
#   make run          run in QEMU and print the labels
#   make check        run and compare with scikit-learn (expected.txt)
#   make show         run and print each firmware label next to the scikit-learn label
CORE ?= m4f
CPU_m0plus := -mcpu=cortex-m0plus -mthumb
CPU_m4f    := -mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16
CPU_m7     := -mcpu=cortex-m7 -mthumb -mfloat-abi=hard -mfpu=fpv5-d16
QEMU_m0plus := mps2-an385
QEMU_m4f    := mps2-an386
QEMU_m7     := mps2-an500

CC := arm-none-eabi-gcc
CFLAGS := -std=c99 -Wall -Werror -Os $(CPU_$(CORE)) -ffunction-sections -fdata-sections
LDFLAGS := -nostartfiles --specs=nano.specs --specs=nosys.specs -Wl,--gc-sections -T mps2.ld
PYTHON ?= python3

firmware.elf: main.c startup.c model.c rows.h mps2.ld
	$(CC) $(CFLAGS) $(LDFLAGS) main.c startup.c model.c -lm -o $@
	arm-none-eabi-size $@

model.c rows.h expected.txt: train.py
	$(PYTHON) train.py $(TRAIN_ARGS)

run: firmware.elf
	@qemu-system-arm -M $(QEMU_$(CORE)) -nographic -monitor none \
	    -semihosting-config enable=on,target=native -kernel firmware.elf 2>&1

check: firmware.elf
	@$(MAKE) -s run > got.txt
	@diff got.txt expected.txt && echo "firmware == scikit-learn on $$(wc -l < got.txt) rows"

show: firmware.elf
	@$(MAKE) -s run | paste - expected.txt | awk 'BEGIN { print "row  firmware in QEMU  scikit-learn" } \
	    { printf "%3d  %16s  %12s  %s\n", NR - 1, $$1, $$2, ($$1 == $$2 ? "same" : "DIFFERENT") }'

clean:
	rm -f firmware.elf model.c rows.h expected.txt got.txt

.PHONY: run check show clean
