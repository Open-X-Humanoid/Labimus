# release-contributor: 新增功能 - Protocol 解析器
# 功能: 解析 TOML 格式的 Protocol Spec 配置文件，生成 ProtocolSpec 数据结构
# 日期: 2026-03-27

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


@dataclass
class StepSpec:
    """步骤规格定义"""
    name: str
    weight: float
    check_prim: str
    check_method: str
    threshold: float = 0.0
    target_prim: Optional[str] = None
    target_zone: Optional[str] = None
    target_volume: Optional[float] = None
    target_temp: Optional[float] = None
    expected_color: Optional[str] = None
    tolerance: float = 0.0
    inside_tolerance: Optional[List[float]] = None
    step_timeout: Optional[float] = None  # 单步超时（秒），None = 使用全局默认值
    action_type: Optional[str] = None      # 动作类型，如 open_door / place / press / weigh
    object_id: Optional[str] = None        # 操作对象逻辑名，对应 prim_library.json 的 key
    preconditions: Optional[List[str]] = None   # 前置步骤名称列表
    postconditions: Optional[List[str]] = None  # 后置步骤名称列表
    precision_threshold: Optional[float] = None  # 精度通过阈值，用于 precision_pass 判定
    precision_unit: Optional[str] = None         # 精度单位，如 "mm" / "g" / "mL"
    stage: Optional[str] = None                  # 多阶段流程内所属阶段，用于 stage-level SP 分解
    comparison: Optional[str] = None             # "above"/"below"/"between"
    threshold_high: Optional[float] = None       # joint_state 上界 / pipette_operation 松开位置
    rebound_distance: float = 0.0001  # Pipette aspiration rebound in metres.
    hold_seconds: float = 0.0  # Continuous evidence required before scoring.
    lift_height: float = 0.02
    require_thumb_or_colift: bool = True
    require_fingertip_proximity: bool = True
    release_clearance: float = 0.02

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'StepSpec':
        return cls(
            name=data['name'],
            weight=data['weight'],
            check_prim=data.get('check_prim', ''),
            check_method=data['check_method'],
            threshold=data.get('threshold', 0.0),
            target_prim=data.get('target_prim'),
            target_zone=data.get('target_zone'),
            target_volume=data.get('target_volume'),
            target_temp=data.get('target_temp'),
            expected_color=data.get('expected_color'),
            tolerance=data.get('tolerance', 0.0),
            inside_tolerance=data.get('inside_tolerance'),
            step_timeout=data.get('step_timeout'),
            action_type=data.get('action_type'),
            object_id=data.get('object_id'),
            preconditions=data.get('preconditions'),
            postconditions=data.get('postconditions'),
            precision_threshold=data.get('precision_threshold'),
            precision_unit=data.get('precision_unit'),
            stage=data.get('stage'),
            comparison=data.get('comparison'),
            threshold_high=data.get('threshold_high'),
            rebound_distance=data.get('rebound_distance', 0.0001),
            hold_seconds=data.get('hold_seconds', 0.0),
            lift_height=data.get('lift_height', 0.02),
            require_thumb_or_colift=data.get('require_thumb_or_colift', True),
            require_fingertip_proximity=data.get('require_fingertip_proximity', True),
            release_clearance=data.get('release_clearance', 0.02),
        )


@dataclass
class ProtocolSpec:
    """Protocol 规格定义"""
    task_name: str
    experiment_type: str
    description: str = ""
    steps: List[StepSpec] = field(default_factory=list)
    ordering: Optional[Dict[str, List[str]]] = None
    precision: Dict[str, float] = field(default_factory=dict)
    check_methods: Dict[str, Dict[str, str]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ProtocolSpec':
        protocol = data.get('protocol', {})
        
        steps = []
        for step_data in protocol.get('steps', []):
            steps.append(StepSpec.from_dict(step_data))
        
        ordering = protocol.get('ordering')
        precision = protocol.get('precision', {})
        check_methods = protocol.get('check_methods', {})
        
        return cls(
            task_name=protocol.get('task_name', ''),
            experiment_type=protocol.get('experiment_type', ''),
            description=protocol.get('description', ''),
            steps=steps,
            ordering=ordering,
            precision=precision,
            check_methods=check_methods,
        )


class ProtocolParser:
    """Protocol Spec 解析器"""
    
    @staticmethod
    def parse(config: Dict[str, Any]) -> ProtocolSpec:
        """解析配置 dict 为 ProtocolSpec 对象"""
        return ProtocolSpec.from_dict(config)
    
    @staticmethod
    def validate(spec: ProtocolSpec) -> List[str]:
        """验证 ProtocolSpec 的有效性，返回错误列表"""
        errors = []
        
        if not spec.task_name:
            errors.append("task_name is required")
        
        if not spec.steps:
            errors.append("at least one step is required")
        
        total_weight = sum(s.weight for s in spec.steps)
        if abs(total_weight - 1.0) > 0.01:
            errors.append(f"step weights sum to {total_weight}, expected 1.0")
        
        for step in spec.steps:
            if not step.name:
                errors.append("step name is required")
            if not step.check_method:
                errors.append(f"step {step.name}: check_method is required")
        
        if spec.ordering:
            required_seq = spec.ordering.get('required_sequence', [])
            step_names = {s.name for s in spec.steps}
            for step_name in required_seq:
                if step_name not in step_names:
                    errors.append(f"ordering references unknown step: {step_name}")
        
        return errors
