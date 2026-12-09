# bagsync VM Setup Manual

How to set up the Python environment for the Sealbot 2.0 bag processing and model tests on a fresh Ubuntu machine or VM.

**NOTE: Please see the bagsync_tutorial video for a breif overview of the common commands and export tabs in the bagsync software**

## 1. What you need

* Ubuntu 22.04 or newer (a VM is fine)
* Python 3.10 or newer
* Git
* ROS 2 Humble, only if you need to read raw rosbags

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git
python3 --version
```

## 2. Get the code

```bash
git clone https://github.com/ncknight-un/Ncknight_Sealbot_System_2026.git
cd Ncknight_Sealbot_System_2026
```

## 3. Create the environment

* The requirements.txt file to create the environment can be found in the parsers_rosbag folder alongside the bagsync package:

```bash
python3 -m venv bagsync-venv
source bagsync-venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Each new terminal needs `source bagsync-venv/bin/activate` again. Your prompt then starts with `(bagsync-venv)`.

## 4. Check it works

```bash
python -c "import torch, numpy, pandas, matplotlib; print('ok', torch.__version__)"
```
