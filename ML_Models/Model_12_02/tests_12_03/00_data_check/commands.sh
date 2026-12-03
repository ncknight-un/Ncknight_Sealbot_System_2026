#!/bin/sh
# run from inside this folder: every command of this test, as it was run
cd "$(dirname "$0")"
/home/nolan-knight/bagsync-venv/bin/python ../_code/data_check.py /home/nolan-knight/Sealbot2.0/ML_Models/Model_12_02/data_flow --test angle --seg_len 130
