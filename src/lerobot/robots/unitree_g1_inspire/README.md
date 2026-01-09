# 环境安装：

## 安装unitree_sdk2_python

git clone https://github.com/unitreerobotics/unitree_sdk2_python.git
cd unitree_sdk2_python
pip3 install -e .

## 安装inspire_hand_sdk

git clone https://github.com/NaCl-1374/inspire_hand_ws.git
cd inspire_hand_ws.git/inspire_hand_sdk
pip install -e .

## 安装pinocchio和casadi

conda install pinocchio casadi -c conda-forge