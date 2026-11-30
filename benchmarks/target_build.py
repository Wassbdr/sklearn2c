"""Build a benchmark firmware for a Cortex-M core, read its size and run it in QEMU.

Method (also stated in the README):
  flash / static RAM   arm-none-eabi-size of the linked ELF minus the same firmware with an
                       empty predictor (target/stub.c); libgcc and libm routines a model pulls
                       in are therefore charged to that model.
  stack                peak stack depth below main() during one pass over the inputs, measured by
                       painting 32 KiB and scanning (the empty predictor reads 0).
  instructions         qemu-system-arm -icount shift=0 (1 instruction = 1 ns of virtual time),
                       SysTick at 25 MHz, minus the empty-predictor loop. QEMU does not model
                       pipeline or memory timing: these are executed instructions, not cycles.
  Cortex-M0+           QEMU has no M0+ mps2 board. The ARMv6-M binary (-mcpu=cortex-m0plus,
                       soft float) runs on mps2-an385 (Cortex-M3), which executes the same
                       instruction stream.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent / "target"
OPT = "-Os"
CORES = {
    "m0plus": {"name": "Cortex-M0+", "flags": ["-mcpu=cortex-m0plus", "-mthumb"], "machine": "mps2-an385"},
    "m4f": {"name": "Cortex-M4F", "machine": "mps2-an386",
            "flags": ["-mcpu=cortex-m4", "-mthumb", "-mfloat-abi=hard", "-mfpu=fpv4-sp-d16"]},
    "m7": {"name": "Cortex-M7", "machine": "mps2-an500",
           "flags": ["-mcpu=cortex-m7", "-mthumb", "-mfloat-abi=hard", "-mfpu=fpv5-d16"]},
}
INSN_PER_TICK = 40  # 1 ns per instruction, SysTick at 25 MHz


def have_toolchain() -> bool:
    return all(shutil.which(t) for t in ("arm-none-eabi-gcc", "arm-none-eabi-size", "qemu-system-arm"))


def write_cases(path: Path, X: np.ndarray, reps: int) -> None:
    X = np.ascontiguousarray(X, dtype=np.float32)
    words = ", ".join(f"0x{w:08x}u" for w in X.view(np.uint32).ravel())
    path.write_text(
        f"#define BENCH_N {X.shape[0]}u\n#define BENCH_F {X.shape[1]}u\n#define BENCH_REPS {reps}u\n"
        "/* float32 bit patterns, so the inputs are exactly the ones the host used */\n"
        f"static const union {{ uint32_t u[{X.size}]; float f[{X.size}]; }} bench_cases = {{ {{ {words} }} }};\n"
        "#define bench_x (bench_cases.f)\n"
    )


def _run(cmd, **kw):
    proc = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd))}\n{proc.stderr[-2000:]}")
    return proc.stdout + proc.stderr  # QEMU writes semihosting output to stderr


def build(work: Path, core: str, sources: list[Path], include_dirs: list[Path] = (), extra_flags=()) -> Path:
    """Compile `sources` (C or C++) plus the harness into work/<core>.elf."""
    flags = CORES[core]["flags"] + [OPT, "-ffunction-sections", "-fdata-sections", f"-I{work}"]
    flags += [f"-I{d}" for d in include_dirs] + list(extra_flags)
    objs = []
    for src in [HERE / "startup.c", HERE / "bench_main.c", *sources]:
        obj = work / f"{core}_{src.stem}.o"
        if src.suffix == ".cpp":
            cc = ["arm-none-eabi-g++", "-std=gnu++11", "-fno-exceptions", "-fno-rtti", "-fno-threadsafe-statics"]
        else:
            cc = ["arm-none-eabi-gcc", "-std=gnu99"]
        _run([*cc, *flags, "-c", str(src), "-o", str(obj)])
        objs.append(str(obj))
    elf = work / f"{core}.elf"
    _run(["arm-none-eabi-gcc", *CORES[core]["flags"], "-nostartfiles", "--specs=nano.specs", "--specs=nosys.specs",
          "-Wl,--gc-sections", "-T", str(HERE / "mem.ld"), *objs, "-lm", "-o", str(elf)])
    return elf


def size(elf: Path) -> dict:
    sec = {}
    for line in _run(["arm-none-eabi-size", "-A", str(elf)]).splitlines():
        m = re.match(r"(\.\S+)\s+(\d+)\s+\d+", line)
        if m:
            sec[m.group(1)] = int(m.group(2))
    text = sec.get(".isr_vector", 0) + sec.get(".text", 0)
    data, bss = sec.get(".data", 0), sec.get(".bss", 0)
    return {"flash": text + data, "ram_static": data + bss}


def run(elf: Path, core: str, timeout: int = 600) -> dict:
    out = _run(["qemu-system-arm", "-M", CORES[core]["machine"], "-nographic", "-monitor", "none",
                "-semihosting-config", "enable=on,target=native", "-icount", "shift=0", "-kernel", str(elf)],
               timeout=timeout, stdin=subprocess.DEVNULL)
    vals = {"P": []}
    for line in out.splitlines():
        m = re.fullmatch(r"([CTSP]) ([0-9a-f]{8})", line.strip())
        if m:
            v = int(m.group(2), 16)
            vals["P"].append(v) if m.group(1) == "P" else vals.__setitem__(m.group(1), v)
    if "T" not in vals:
        raise RuntimeError(f"no result from {elf}: {out[-300:]}")
    cal = vals["C"] * INSN_PER_TICK  # the calibration loop executes 2,000,000 instructions
    if abs(cal - 2_000_000) > 200:
        raise RuntimeError(f"SysTick calibration off: {cal} instructions measured for 2,000,000")
    return {"insn_total": vals["T"] * INSN_PER_TICK, "stack": vals["S"], "pred": np.array(vals["P"], dtype=np.uint32)}


def measure(work: Path, core: str, sources: list[Path], include_dirs, n: int, reps: int, baseline: dict,
            extra_flags=()) -> dict:
    elf = build(work, core, sources, include_dirs, extra_flags)
    s, r = size(elf), run(elf, core)
    return {
        "flash": s["flash"] - baseline["flash"],
        "ram_static": s["ram_static"] - baseline["ram_static"],
        "stack": r["stack"],
        "insn": (r["insn_total"] - baseline["insn_total"]) / (n * reps),
        "pred": r["pred"],
    }


def measure_baseline(work: Path, core: str) -> dict:
    elf = build(work, core, [HERE / "stub.c"])
    return {**size(elf), **run(elf, core)}
