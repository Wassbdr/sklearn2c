# Real terminal run for showcase/videos/demo.mp4 (nothing replayed). Run by showcase/make_showcase.sh.
# Lines starting with "# @scene" are read by showcase/video/demo.py:
#   # @scene zoom=<factor> delay=<seconds before the zoom> | <caption>
Output showcase/work/demo_raw.webm
Require sklearn2c
Require gcc
Require qemu-system-arm

Set Shell bash
Set FontFamily "JetBrains Mono"
Set FontSize 30
Set Width 1920
Set Height 960
Set Padding 30
Set Framerate 20
Set TypingSpeed 22ms
Set Theme "Catppuccin Mocha"

Hide
Type "export PS1='\[\e[1;32m\]$ \[\e[0m\]' REPO=$PWD && mkdir -p showcase/work/demo && cd showcase/work/demo && rm -f * && make -s -C $REPO/examples/firmware clean && clear" Enter
Sleep 1s
Show

# @scene zoom=1.0 delay=0 | 1/5  Train a scikit-learn tree on vibration data, fault codes 10 / 20 / 30
Type "python $REPO/examples/train_fault_classifier.py | fold -sw 96" Enter
Sleep 2.2s
Sleep 2.8s

# @scene zoom=1.0 delay=0 | 2/5  Export: one C99 file, no malloc, labels kept as 10 / 20 / 30
Type "clear && sklearn2c fault_tree.joblib -o fault_tree.c && sed -n '36,46p' fault_tree.c" Enter
Sleep 2s
# @scene zoom=1.4 delay=0 | 2/5  Every split is an integer compare on the float's bit pattern
Sleep 6s

# @scene zoom=1.0 delay=0 | 3/5  Verify: compile the C with gcc and compare it with predict()
Type "clear && sklearn2c fault_tree.joblib -o fault_tree.c --verify-data fault_test.csv" Enter
Sleep 2.5s
# @scene zoom=1.25 delay=0 | 3/5  900 held-out rows, 0 mismatches, labels exactly equal
Sleep 3.5s
# @scene zoom=1.0 delay=0 | 3/5  Fixed point is opt-in and gets the same check
Type "sklearn2c fault_tree.joblib -o fault_q.c --quantize int8 --calibration fault_test.csv --verify" Enter
Sleep 2.5s
Sleep 3.5s

# @scene zoom=1.0 delay=0 | 4/5  Firmware: a wine forest built for Cortex-M0+, bare metal
Type "clear && make -s -C $REPO/examples/firmware check CORE=m0plus" Enter
Sleep 4s
# @scene zoom=1.4 delay=0 | 4/5  QEMU runs the firmware: its labels equal scikit-learn's
Sleep 5s

# @scene zoom=1.0 delay=0 | 5/5  Compare with m2cgen, emlearn, micromlgen and TL2cgen, same fitted models
Type "clear && python $REPO/benchmarks/report.py --summary | tail -n +3" Enter
Sleep 2s
# @scene zoom=1.0 delay=0 | 5/5  Inputs where the compiled C differs from predict(): sklearn2c 0
Sleep 5s
# @scene zoom=1.0 delay=0 | 5/5  Flash, RAM and instructions on Cortex-M0+, M4F and M7: wins / runs
Sleep 5.5s
