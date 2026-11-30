# Live terminal demo (computed on the spot, nothing replayed). Run via showcase/make_showcase.sh
Output showcase/work/demo.webm
Require sklearn2c
Require gcc
Require qemu-system-arm

Set Shell bash
Set FontSize 15
Set Width 1280
Set Height 720
Set Padding 18
Set TypingSpeed 10ms
Set Theme "Catppuccin Mocha"

Hide
Type "export PS1='\[\e[1;32m\]$ \[\e[0m\]' REPO=$PWD && mkdir -p showcase/work/demo && cd showcase/work/demo && rm -f * && clear" Enter
Sleep 500ms
Show

Type "# sklearn2c: scikit-learn model -> plain C, checked against the compiled code (live run)" Enter
Type "python $REPO/examples/train_fault_classifier.py   # fault codes 10/20/30" Enter
Sleep 2s
Type "sklearn2c fault_tree.joblib -o fault_tree.c --verify-data fault_test.csv && sed -n '15,18p;35,43p' fault_tree.c" Enter
Sleep 4s
Type "sklearn2c fault_tree.joblib -o fault_q.c --quantize int8 --calibration fault_test.csv --verify | tail -1" Enter
Sleep 3.5s
Type "clear && make -s -C $REPO/examples/firmware check CORE=m0plus   # wine forest, bare-metal Cortex-M0+ firmware in QEMU" Enter
Sleep 9s
Type "clear && python $REPO/benchmarks/report.py --summary   # 153 models, seeds 0 1 2, against four reference tools" Enter
Sleep 9s
