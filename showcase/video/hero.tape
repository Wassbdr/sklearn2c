# Real terminal run for the README GIF, showcase/demo.gif (nothing replayed). Run by showcase/make_showcase.sh.
Output showcase/work/hero.webm
Require sklearn2c
Require gcc
Require qemu-system-arm

Set Shell bash
Set FontFamily "JetBrains Mono"
Set FontSize 22
Set Width 1280
Set Height 720
Set Padding 20
Set Framerate 20
Set TypingSpeed 18ms
Set Theme "Catppuccin Mocha"

Hide
Type "export PS1='\[\e[1;32m\]$ \[\e[0m\]' REPO=$PWD && mkdir -p showcase/work/hero && cd showcase/work/hero && rm -f * && python $REPO/examples/train_fault_classifier.py >/dev/null && make -s -C $REPO/examples/firmware clean && clear" Enter
Sleep 4s
Show

Type "# scikit-learn model -> one C file, checked against the compiled code" Enter
Type "sklearn2c fault_tree.joblib -o fault_tree.c --verify-data fault_test.csv" Enter
Sleep 2.5s
Type "sed -n '36,42p' fault_tree.c   # splits are integer compares" Enter
Sleep 3s
Type "make -s -C $REPO/examples/firmware check CORE=m0plus   # Cortex-M0+ firmware in QEMU" Enter
Sleep 6s
