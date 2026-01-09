from multiprocessing import Array, Lock
import numpy as np
import logging

from robot_control.robot_arm import G1_29_ArmController
from robot_control.robot_hand_inspire_ftp import Inspire_Controller
from robot_control.robot_arm_ik_fk import G1_29_ArmIK_fk
from ..base_robot import BaseRobot
from configuration_g1_robot import G1_29_RobotConfig
from unitree_sdk2py.core.channel import ChannelPublisher
from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_
import pinocchio as pin

logger = logging.getLogger(__name__)


class Unitree_G1_Inspire(BaseRobot):

    config_class = G1_29_RobotConfig
    def __init__(self, config=G1_29_RobotConfig):
        super().__init__(config)
        self.arm_controller = None
        self.hand_controller = None
        self.arm_ik_fk = G1_29_ArmIK_fk()

        if self.config.enable_hand_control:
            left_size = getattr(self.config, 'left_hand_array_size', 75)   # (25,3) human pose
            right_size = getattr(self.config, 'right_hand_array_size', 75)
            state_size = getattr(self.config, 'hand_state_array_size', 12)  # 6+6 actual joint states
            action_size = getattr(self.config, 'hand_action_array_size', 12)  # 6+6 target actions

            self.left_hand_pos_array = Array('d', left_size, lock=True)
            self.right_hand_pos_array = Array('d', right_size, lock=True)
            self.dual_hand_state_array = Array('d', state_size, lock=False)
            self.dual_hand_action_array = Array('d', action_size, lock=False)
            self.dual_hand_data_lock = Lock()

    def _connect_arm(self):
        """连接手臂和手部控制器"""
        logger.info("Connecting to G1 arm and Inspire hand controllers...")
        
        try:
            # 连接手臂控制器
            logger.info("Connecting to G1 arm controller...")
            self.arm_controller = G1_29_ArmController(
                motion_mode=self.config.motion_mode,
                simulation_mode=self.config.simulation_mode
            )
            logger.info("G1 arm controller connected successfully.")

            # 连接手部控制器（Inspire）
            if self.config.enable_hand_control:
                logger.info("Connecting to Inspire hand controller...")
                self.hand_controller = Inspire_Controller(
                    left_hand_array=self.left_hand_pos_array,
                    right_hand_array=self.right_hand_pos_array,
                    dual_hand_data_lock=self.dual_hand_data_lock,
                    dual_hand_state_array=self.dual_hand_state_array,
                    dual_hand_action_array=self.dual_hand_action_array,
                    fps=getattr(self.config, 'control_frequency_hz', 50.0),
                    Unit_Test=getattr(self.config, 'hand_unit_test', False),
                    simulation_mode=self.config.simulation_mode
                )
                logger.info("Inspire hand controller connected successfully.")

            self.is_connected = True
            logger.info("G1_29_Robot fully connected.")

        except Exception as e:
            logger.error(f"Failed to connect G1_29_Robot: {e}")
            self._disconnect_arm()
            raise

    def _disconnect_arm(self):
        """断开连接"""
        if not self.is_connected:
            return

        # 停止手臂运动
        if self.arm_controller is not None:
            try:
                self.arm_controller.ctrl_dual_arm_go_home()
                logger.info("Arm moved to home position.")
            except Exception as e:
                logger.warning(f"Failed to move arm to home: {e}")

        # 停止手部控制器
        if self.hand_controller is not None:
          pass

        # 重置控制器
        self.arm_controller = None
        self.hand_controller = None
        self.is_connected = False
        logger.info("G1_29_Robot disconnected.")

    def _get_joint_state(self):
        """获取完整关节状态（26维：14臂 + 12手）

        Returns:
            np.ndarray: shape (26,), dtype float64
                - [0:14]:  dual-arm joint positions (rad)
                - [14:26]: hand joint states (normalized [0,1]) — from dual_hand_state_array
        """
        if not self.is_connected or self.arm_controller is None:
            return np.zeros(26, dtype=np.float64)

        try:
            # Get arm state
            q_arm = self.arm_controller.get_current_dual_arm_q()
            if not isinstance(q_arm, np.ndarray) or q_arm.shape != (14,):
                logger.warning(f"Invalid arm state: {q_arm}")
                q_arm = np.zeros(14, dtype=np.float64)

            # Get hand state 
            hand_state = np.zeros(12, dtype=np.float64)
            if self.config.enable_hand_control and self.dual_hand_state_array is not None:
                try:
                    # Safe read from shared memory (no lock needed for lock=False Array)
                    hand_state[:] = np.frombuffer(self.dual_hand_state_array.get_obj(), dtype=np.float64)[:12]
                except Exception as e:
                    logger.warning(f"Failed to read dual_hand_state_array: {e}")
                    hand_state = np.zeros(12, dtype=np.float64)

            # Concatenate & validate
            joint_state = np.concatenate([q_arm, hand_state], dtype=np.float64)
            return joint_state if len(joint_state) == 26 else np.zeros(26, dtype=np.float64)

        except Exception as e:
            logger.error(f"_get_joint_state error: {e}", exc_info=True)
            return np.zeros(26, dtype=np.float64)
        
    def _set_joint_state(self, joint_state: np.ndarray):
        """设置所有关节状态（26维：14臂 + 6左 + 6右）

        Hand control: joint_state[14:20] & [20:26] are treated as DIRECT normalized targets ([0,1]).
        This bypasses retargeting and is intended for debugging/calibration.
        """
        if not self.is_connected or self.arm_controller is None:
            logger.warning("Robot not connected.")
            return

        if len(joint_state) != 26:
            logger.error(f"Expected 26 joints, got {len(joint_state)}")
            return

        try:
            q_arm = joint_state[:14]

            # Control arm 
            if self.config.arm_smooth_enabled:
                current_q = self.arm_controller.get_current_dual_arm_q()
                delta = q_arm - current_q
                velocity_limit = self.config.arm_velocity_limit
                control_dt = self.config.control_dt
                motion_scale = np.max(np.abs(delta)) / (velocity_limit * control_dt)
                clipped_q = current_q + delta / max(motion_scale, 1.0)
                self.arm_controller.ctrl_dual_arm(clipped_q, np.zeros_like(clipped_q))
            else:
                self.arm_controller.ctrl_dual_arm(q_arm, np.zeros_like(q_arm))

            #  Control hand: use joint_state[14:26] as direct [0,1] targets
            if self.config.enable_hand_control and self.hand_controller is not None:
                try:
                    left_q_norm = np.clip(joint_state[14:20], 0.0, 1.0)   # left hand (6,)
                    right_q_norm = np.clip(joint_state[20:26], 0.0, 1.0)  # right hand (6,)
                    self.hand_controller.set_hand_direct(left_q_norm, right_q_norm)
                except Exception as e:
                    logger.error(f"Hand direct control failed: {e}")

        except Exception as e:
            logger.error(f"Failed to set joint state: {e}")


    def _get_ee_state(self):
        if not self.is_connected or self.arm_controller is None:
            return np.zeros(24)

        try:
            q_arm = self.arm_controller.get_current_dual_arm_q()
            L_pose, R_pose = self.arm_ik_fk.forward_kinematics(q_arm)

            L_pos = L_pose[:3, 3]
            L_rpy = pin.rpy.matrixToRpy(L_pose[:3, :3])
            R_pos = R_pose[:3, 3]
            R_rpy = pin.rpy.matrixToRpy(R_pose[:3, :3])

            # 手部状态
            hand_state = np.zeros(12, dtype=np.float64)
            if self.config.enable_hand_control and self.dual_hand_state_array is not None:
                try:
                    # Safe read from shared memory (no lock needed for lock=False Array)
                    hand_state[:] = np.frombuffer(self.dual_hand_state_array.get_obj(), dtype=np.float64)[:12]
                except Exception as e:
                    logger.warning(f"Failed to read dual_hand_state_array: {e}")
                    hand_state = np.zeros(12, dtype=np.float64)

            ee_state = np.concatenate([
                L_pos, L_rpy,   # 左末端 6D
                R_pos, R_rpy,   # 右末端 6D
                hand_state
            ])

            if len(ee_state) != 24:
                logger.warning(f"EE state dimension mismatch: {len(ee_state)} != 24")
                return np.zeros(24)
            return ee_state

        except Exception as e:
            logger.error(f"Failed to get ee state: {e}")
            return np.zeros(24)

    def _set_ee_state(self, ee_state: np.ndarray):
        
        
        """设置末端执行器状态（24维）"""
        if not self.is_connected or self.arm_controller is None:
            logger.warning("Robot not connected.")
            return

        if len(ee_state) != 24:
            logger.error(f"Expected 24 dimensions, got {len(ee_state)}")
            return

        try:
            L_pos = ee_state[0:3]
            L_rpy = ee_state[3:6]
            R_pos = ee_state[6:9]
            R_rpy = ee_state[9:12]
            q_lhand = ee_state[12:18]  # left hand 6
            q_rhand = ee_state[18:24]  # right hand 6

            L_pitch = L_rpy[1]
            R_pitch = R_rpy[1]
            singularity_threshold_rad = self.config.singularity_threshold 
            
            if abs(abs(L_pitch) - np.pi/2) < singularity_threshold_rad:
                logger.warning(f"Left RPY near singularity: pitch={np.degrees(L_pitch):.1f}° (|pitch|≈90°)")
            if abs(abs(R_pitch) - np.pi/2) < singularity_threshold_rad:
                logger.warning(f"Right RPY near singularity: pitch={np.degrees(R_pitch):.1f}° (|pitch|≈90°)")


            L_rot = pin.rpy.rpyToMatrix(*L_rpy)
            L_tf_se3 = pin.SE3(L_rot, L_pos)
            L_tf = L_tf_se3.homogeneous

            R_rot = pin.rpy.rpyToMatrix(*R_rpy)
            R_tf_se3 = pin.SE3(R_rot, R_pos)
            R_tf = R_tf_se3.homogeneous

            current_q = self.arm_controller.get_current_dual_arm_q()
            current_dq = self.arm_controller.get_current_dual_arm_dq()

            sol_q, sol_tauff = self.arm_ik_fk.solve_ik(
                left_wrist=L_tf,
                right_wrist=R_tf,
                current_lr_arm_motor_q=current_q,
                current_lr_arm_motor_dq=current_dq
            )

            self.arm_controller.ctrl_dual_arm(sol_q, sol_tauff)

            if self.config.enable_hand_control and self.hand_controller is not None:
                try:
                    left_q_norm = np.clip(q_lhand, 0.0, 1.0)   # left hand (6,)
                    right_q_norm = np.clip(q_rhand, 0.0, 1.0)  # right hand (6,)
                    self.hand_controller.set_hand_direct(left_q_norm, right_q_norm)
                except Exception as e:
                    logger.error(f"Hand direct control failed: {e}")
          

        except Exception as e:
            logger.error(f"Failed to set ee state: {e}")

   