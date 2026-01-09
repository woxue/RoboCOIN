from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from lerobot.robots import RobotConfig

from ..base_robot import BaseRobotConfig

@RobotConfig.register_subclass("g1_robot")
@dataclass
class G1_29_RobotConfig(BaseRobotConfig):
    # 机器人基本信息
    robot_type: str = "g1"
    robot_name: str = "Unitree"
    
    # === 连接配置 ===
    motion_mode: bool = True
    simulation_mode: bool = False
    enable_hand_control: bool = True
 
    hand_unit_test: bool = False
    left_hand_array_size: 75
    right_hand_array_size: 75
    hand_state_array_size: 12
    hand_action_array_size: 12

    # === 控制配置 ===
    arm_smooth_enabled: bool = True
    arm_velocity_limit: float = 1.0
    control_dt: float = 0.01
    singularity_threshold: float = 0.05
    control_frequency_hz: int = 50
    
    # === 关节配置 ===
    joint_names: List[str] = field(default_factory=lambda: [
        # 左臂 (7) 
        "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw",
        "left_elbow", "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",

        # 右臂 (7)
        "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw",
        "right_elbow", "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",

        # 左手 (6) 
        "L_pinky_proximal_joint",    
        "L_ring_proximal_joint",      
        "L_middle_proximal_joint",    
        "L_index_proximal_joint",      
        "L_thumb_proximal_pitch_joint", 
        "L_thumb_proximal_yaw_joint",   

        # 右手 (6)
        "R_pinky_proximal_joint",    
        "R_ring_proximal_joint",     
        "R_middle_proximal_joint",    
        "R_index_proximal_joint",     
        "R_thumb_proximal_pitch_joint", 
        "R_thumb_proximal_yaw_joint",   
    ])
        
    joint_units: List[str] = field(default_factory=lambda: [
        "radian", "radian", "radian", "radian", "radian", "radian", "radian",  # left arm
        "radian", "radian", "radian", "radian", "radian", "radian", "radian",  # right arm
        "radian", "radian", "radian", "radian", "radian", "radian",  # left hand
        "radian", "radian", "radian", "radian", "radian", "radian",  # right hand
    ])
    
    # === 末端执行器配置 ===
    ee_names: List[str] = field(default_factory=lambda: [
        "left_ee_pose",   # 6D pose
        "right_ee_pose",  # 6D pose
        "left_hand_joints",   # 6D
        "right_hand_joints",  # 6D
    ])
    
    pose_units: List[str] = field(default_factory=lambda: [
        "m", "m", "m", "radian", "radian", "radian",   # left EE (6D)
        "m", "m", "m", "radian", "radian", "radian",   # right EE (6D)
        "radian", "radian", "radian", "radian", "radian", "radian", # left hand (6D)
        "radian", "radian", "radian", "radian", "radian", "radian",  # right hand (6D)
    ])