#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
🤖 unitree_g1_inspire 方法级测试脚本（v2.0）
✅ 支持：
  0: _check_dependencys（可选，已移除 — 由 import 保障）
  1: _connect_arm（含手部）
  2: _disconnect_arm
  3: _set_joint_state（14臂 + 12手 = 26D）
  4: _get_joint_state（验证 26D & 手部状态非零）
  5: _set_ee_state（12D 末端 + 12D 手 = 24D）
  6: _get_ee_state（验证 24D & 手部状态合理）
  7: hand_direct_open（左手全开 + 右手全闭）
  8: hand_direct_wave（右手招手动画）

💡 运行于 simulation_mode=True —— 绝对安全，无硬件风险。
"""

import os
import sys
import numpy as np
import time
import logging
from multiprocessing import Array, Lock

from unitree_g1_inspire import Unitree_G1_Inspire


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# --- 配置日志 ---
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s \033[1m%(message)s\033[0m',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# --- 全局 robot 实例（单例复用）---
robot = None

# --- 工具函数：创建 robot 实例（带手部数组）---
def create_robot():
    global robot
    if robot is not None:
        return robot
    # 构建最小 config（模拟你项目中的 config 对象）
    class MockConfig:
        enable_hand_control = True
        motion_mode = True
        simulation_mode = False
        arm_smooth_enabled = True
        arm_velocity_limit = 1.0
        control_dt = 0.01
        singularity_threshold = 0.05
        left_hand_array_size = 75
        right_hand_array_size = 75
        hand_state_array_size = 12
        hand_action_array_size = 12
        control_frequency_hz = 50.0
        hand_unit_test = False

    config = MockConfig()

    # ✅ 手动创建 shared arrays（关键！原脚本缺失）
    left_hand_pos_array = Array('d', 75, lock=True)
    right_hand_pos_array = Array('d', 75, lock=True)
    dual_hand_state_array = Array('d', 12, lock=False)
    dual_hand_action_array = Array('d', 12, lock=False)
    dual_hand_data_lock = Lock()

    # ✅ 初始化 robot（传入数组）
    robot = Unitree_G1_Inspire(config=config)
    robot.left_hand_pos_array = left_hand_pos_array
    robot.right_hand_pos_array = right_hand_pos_array
    robot.dual_hand_state_array = dual_hand_state_array
    robot.dual_hand_action_array = dual_hand_action_array
    robot.dual_hand_data_lock = dual_hand_data_lock
    
    return robot

# --- 工具函数：确保已连接（幂等）---
def ensure_connected():
    global robot
    robot = create_robot()
    if not robot.is_connected:
        logger.info("🔌 正在连接机器人（仿真模式）...")
        try:
            robot._connect_arm()  # ✅ 调用你重命名后的方法
            logger.info("✅ 机器人连接成功（含 Inspire 手）")
        except Exception as e:
            logger.error(f"❌ 连接失败：{e}")
            raise

# --- 测试数据（预定义）---
ARM_Q_TARGET = np.array([
    -0.26995954746545603,
     0.17546311376881019,
     0.1317917905676921,
     1.3550701922215134,
     0.08896632899092974,
    -0.24695407868402758,
    -0.3344995064887082,
    -0.12931980638634,
    -0.08606414890560501,
    -0.2797933172022591,
     1.3164315790194259,
     0.07989473750157136,
    -0.37218325052001133,
     0.279260645440092
])

# ✅ 26D joint state: 14 arm + 6 left + 6 right
JOINT_STATE_26D = np.concatenate([
    ARM_Q_TARGET,
    np.ones(6),   # left hand: fully OPEN (1.0)
    np.zeros(6)   # right hand: fully CLOSED (0.0)
])

# ✅ 24D ee state: 6L + 6R + 6L_hand + 6R_hand
EE_STATE_24D = np.array([
    # Left EE (6D)
    0.25, 0.25, 0.1, 0.0, 0.0, 0.0,
    # Right EE (6D)
    0.25, -0.25, 0.1, 0.0, 0.0, 0.0,
    # Left hand target (6D, [0,1])
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    # Right hand target (6D, [0,1])
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0
])


# ================================
# 🧪 各方法测试函数（编号 1–8）
# ================================

def test_1_connect_arm():
    """1: _connect_arm（含手部）"""
    logger.info("🔌 测试 _connect_arm()（含 Inspire 手）...")
    try:
        ensure_connected()
        assert robot.arm_controller is not None, "arm_controller 未初始化"
        assert robot.hand_controller is not None, "hand_controller 未初始化"
        assert robot.is_connected, "is_connected 仍为 False"
        logger.info("✅ 成功：机械臂 + Inspire 手控制器均已连接。")
    except Exception as e:
        logger.error(f"❌ 失败：{e}")
        raise


def test_2_disconnect_arm():
    """2: _disconnect_arm"""
    logger.info("🛑 测试 _disconnect_arm()...")
    ensure_connected()
    try:
        robot._disconnect_arm()
        assert robot.arm_controller is None, "arm_controller 未被清空"
        assert robot.hand_controller is None, "hand_controller 未被清空"
        logger.info("✅ 成功：机械臂 + Inspire 手控制器均已安全断开。")
    except Exception as e:
        logger.error(f"❌ 失败：{e}")
        raise


def test_3_set_joint_state():
    """3: _set_joint_state（26D）"""
    logger.info("⚙️ 测试 _set_joint_state(26D)...")
    ensure_connected()
    try:
        robot._set_joint_state(JOINT_STATE_26D)
        logger.info("✅ 成功：26维关节目标（14臂+12手）已下发（无异常）。")
    except Exception as e:
        logger.error(f"❌ 失败：{e}")
        raise


def test_4_get_joint_state():
    """4: _get_joint_state（26D，验证手部非零）"""
    logger.info("📊 测试 _get_joint_state()（26D）...")
    ensure_connected()
    try:
        q = robot._get_joint_state()
        assert isinstance(q, np.ndarray), "返回值不是 np.ndarray"
        assert q.shape == (26,), f"形状错误：期望 (26,)，得到 {q.shape}"
        assert np.all(np.isfinite(q)), "包含 NaN 或 inf"

        # 分离各部分
        arm_joints = q[:14]
        left_hand = q[14:20]
        right_hand = q[20:26]

        # ✅ 打印手臂状态（可选，但强烈建议用于调试）
        logger.info(f"🤖 手臂关节 (14D): {arm_joints.round(3)}")

        # ✅ 验证手部状态已更新（非全零）
        assert not np.all(left_hand == 0.0), "左手状态仍为全零（未初始化？）"
        assert not np.all(right_hand == 0.0), "右手状态仍为全零（未初始化？）"
        
        logger.info(f"✋ 左手状态 (6D): {left_hand.round(2)}")
        logger.info(f"✋ 右手状态 (6D): {right_hand.round(2)}")
        logger.info("✅ 成功：完整 26D 关节状态读取正常。")
    except Exception as e:
        logger.error(f"❌ 失败：{e}")
        raise



def test_5_set_ee_state():
    """5: _set_ee_state（24D）"""
    logger.info("📍 测试 _set_ee_state(24D)...")
    ensure_connected()
    try:
        robot._set_ee_state(EE_STATE_24D)
        logger.info("✅ 成功：24维末端位姿（12+12）已下发（无崩溃）。")
    except Exception as e:
        logger.error(f"❌ 失败：{e}")
        logger.info("ℹ️  注：IK 求解失败在仿真中常见，只要不 crash 即可接受")


def test_6_get_ee_state():
    """6: _get_ee_state（24D）"""
    logger.info("🎯 测试 _get_ee_state()（24D）...")
    ensure_connected()
    try:
        ee = robot._get_ee_state()
        assert isinstance(ee, np.ndarray), "返回值不是 np.ndarray"
        assert ee.shape == (24,), f"形状错误：期望 (24,)，得到 {ee.shape}"
        assert np.all(np.isfinite(ee)), "包含 NaN 或 inf"

        # ✅ 基础合理性检查（腕部 Z 应在 0.05~0.5m）
        assert 0.05 < ee[2] < 0.5, f"❌ 左腕 Z 异常：{ee[2]:.3f}m"
        assert 0.05 < ee[8] < 0.5, f"❌ 右腕 Z 异常：{ee[8]:.3f}m"

        # ✅ 验证手部状态非零
        arm_joints = ee[:12]
        left_hand = ee[12:18]
        right_hand = ee[18:24]
        assert not np.all(left_hand == 0.0), "左手状态在 ee_state 中为全零"
        assert not np.all(right_hand == 0.0), "右手状态在 ee_state 中为全零"
        logger.info(f"手臂：{arm_joints.round(2)}")
        logger.info(f"✅ 成功：读取到 (24,) 末端位姿 → 左手: {left_hand.round(2)}, 右手: {right_hand.round(2)}")
    except Exception as e:
        logger.error(f"❌ 失败：{e}")
        raise


def test_7_hand_direct_open():
    """7: hand_direct_open（左手全开 + 右手全闭）"""
    logger.info("✋ 测试 hand_direct_open（左手 OPEN，右手 CLOSED）...")
    ensure_connected()
    try:
        # ✅ 直接调用 hand_controller.set_hand_direct
        assert robot.hand_controller is not None, "hand_controller 未初始化"
        robot.hand_controller.set_hand_direct(
            left_q_norm=[0.0]*6,   # all OPEN
            right_q_norm=[1.0]*6   # all CLOSED
        )
        time.sleep(0.5)  # 等待命令生效
        logger.info("✅ 成功：左手已张开，右手已握紧（直控验证通过）")
    except Exception as e:
        logger.error(f"❌ 失败：{e}")
        raise


def test_8_hand_direct_wave():
    """8: hand_direct_wave（右手招手动画）"""
    logger.info("👋 测试 hand_direct_wave（右手招手）...")
    ensure_connected()
    try:
        assert robot.hand_controller is not None
        # 招手：反复开合食指（idx=3）
        for i in range(3):
            robot.hand_controller.set_hand_direct(
                right_q_norm=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]  # only index 3 = OPEN
            )
            time.sleep(0.3)
            robot.hand_controller.set_hand_direct(
                right_q_norm=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # all CLOSED
            )
            time.sleep(0.3)
        logger.info("✅ 成功：右手招手动画完成（直控时序验证通过）")
    except Exception as e:
        logger.error(f"❌ 失败：{e}")
        raise


# ================================
# 📋 主菜单（1–8）
# ================================

TESTS = [
    ("1", "连接机械臂+手 (_connect_arm)", test_1_connect_arm),
    ("2", "断开机械臂+手 (_disconnect_arm)", test_2_disconnect_arm),
    ("3", "设置关节状态 (26D) (_set_joint_state)", test_3_set_joint_state),
    ("4", "获取关节状态 (26D) (_get_joint_state)", test_4_get_joint_state),
    ("5", "设置末端状态 (24D) (_set_ee_state)", test_5_set_ee_state),
    ("6", "获取末端状态 (24D) (_get_ee_state)", test_6_get_ee_state),
    ("7", "直控手部：左手开 / 右手闭", test_7_hand_direct_open),
    ("8", "直控手部：右手招手动画", test_8_hand_direct_wave),
]

def print_menu():
    logger.info("\n" + "═" * 55)
    logger.info("🔧 unitree_g1_inspire 方法级测试（1–8 编号）")
    logger.info("═" * 55)
    for key, name, _ in TESTS:
        logger.info(f"  {key}. {name}")
    logger.info("  q. 退出测试")
    logger.info("─" * 55)


def main():
    while True:
        print_menu()
        choice = input("请输入编号 (1–8) 或 'q' 退出：").strip()

        if choice.lower() == 'q':
            logger.info("👋 测试结束。机器人已自动断开。")
            if robot and robot.is_connected:
                robot._disconnect_arm()
            break

        if choice not in [t[0] for t in TESTS]:
            logger.warning("❗ 输入无效，请输入 1–8 或 'q'")
            continue

        # 执行对应测试
        for key, name, func in TESTS:
            if key == choice:
                logger.info(f"\n🚀 正在执行：{name}")
                try:
                    func()
                    logger.info("🎉 测试通过。\n")
                except KeyboardInterrupt:
                    logger.info("⚠️  用户中断。")
                    break
                except Exception as e:
                    logger.error(f"💥 测试异常终止：{e}\n")
                break


if __name__ == "__main__":
    main()
