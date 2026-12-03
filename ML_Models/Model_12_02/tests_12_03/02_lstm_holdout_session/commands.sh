#!/bin/sh
# run from inside this folder: every command of this test, as it was run
cd "$(dirname "$0")"
/home/nolan-knight/bagsync-venv/bin/python ../_code/window_sweep.py /home/nolan-knight/Sealbot2.0/ML_Models/Model_12_02/data_flow --out_dir . --transfer --hidden 8 32 128 --windows 1 16 64 --seeds 1 2 3 --jobs 2 --drop_tags 0,7,9,10,20,8,16
