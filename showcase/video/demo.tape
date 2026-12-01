# Real terminal run for showcase/videos/demo.mp4 (nothing replayed). Run by showcase/make_showcase.sh.
# Lines starting with "# @" are read by showcase/video/demo.py:
#   # @shot <caption>          a new numbered shot
#   # @zoom 1                  the whole terminal
#   # @zoom auto               fit what the terminal shows at the end of this zoom
#   # @zoom lines=<a>-<b>      fit terminal lines a to b (1 is the top line)
#   # @focus lines=<a>-<b>     dim every line but a to b;  # @focus off  ends it
Output showcase/work/demo_raw.webm
Require sklearn2c
Require gcc
Require qemu-system-arm

Set Shell bash
Set FontFamily "JetBrains Mono"
Set FontSize 32
Set Width 1920
Set Height 960
Set Padding 30
Set Framerate 20
Set TypingSpeed 15ms
Set Theme "Catppuccin Mocha"

Hide
Type "export PS1='\[\e[1;32m\]$ \[\e[0m\]' REPO=$PWD && mkdir -p showcase/work/demo && cd showcase/work/demo && rm -rf ./* && ln -s $REPO/examples ex && ln -s $REPO/examples/firmware fw && ln -s $REPO/benchmarks bench && make -s -C fw clean && clear" Enter
Sleep 1s
Show

# @shot Train a scikit-learn tree on vibration data, fault codes 10 / 20 / 30
# @zoom auto
Type "python ex/train_fault_classifier.py | fold -sw 80" Enter
Sleep 2.6s

# @shot Export one C99 file: every split is an integer compare on the float's bits
# @zoom auto
Type "sklearn2c fault_tree.joblib -o fault_tree.c && sed -n '36,46p' fault_tree.c" Enter
Sleep 4.8s

# @shot Verify: the C is compiled with gcc and compared with predict() on held-out rows
# @zoom 1
Type "clear; sklearn2c fault_tree.joblib -o fault_tree.c --verify-data fault_test.csv" Enter
Sleep 1.5s
# @zoom auto
Sleep 3s

# @shot Fixed point is opt-in and gets the same check
# @zoom auto
Type "sklearn2c fault_tree.joblib -o q.c --quantize int8 --calibration fault_test.csv --verify" Enter
Sleep 4.5s

# @shot Build a wine forest into bare-metal firmware for Cortex-M0+
# @zoom auto
Type "make -s -C fw check CORE=m0plus" Enter
Sleep 5.2s

# @shot QEMU runs the firmware: each label it prints next to the scikit-learn label
# @zoom 1
Type `clear; make -s -C fw show CORE=m0plus | awk '{ print; system("sleep .15") }'` Enter
Sleep 0.6s
# @zoom auto
Sleep 6s

# @shot Same fitted models given to m2cgen, emlearn, micromlgen and TL2cgen
# @zoom 1
Type "clear; python bench/report.py --summary | tail -n +3" Enter
Sleep 0.8s
# @zoom auto
Sleep 4s

# @shot Claim 1: the compiled C never differs from predict()
# @focus lines=1-2
Sleep 4s

# @shot Claim 2: smaller than the reference in most runs, not in all
# @focus lines=9-15
Sleep 5s
# @focus off

# @shot Flash and RAM of a random forest on each core, drawn from the same results
# @zoom 1
Type "clear; python bench/report.py --bars" Enter
Sleep 0.4s
# @zoom auto
Sleep 9s
