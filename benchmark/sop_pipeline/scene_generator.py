# release-contributor: 新增功能 - 场景生成器
# 功能: 调用 LLM 将任务描述转为场景配置 (scene.json)
# 日期: 2026-03-28
# 参考 GenieSim 的 INSTRUCTION_TEMPLATE 模式

import json
import os
from typing import Dict, Any, Optional


SCENE_TEMPLATE = {
    "nacl_dissolution": {
        "description": "制备氯化钠溶液",
        "template": "将 {mass}g {reagent1} 加入 {container1}，加入 {volume}mL {reagent2}，加热至 {temp}°C搅拌溶解",
        "required_objects": ["reagent1", "reagent2", "container1", "heating_device"],
        "required_reagents": ["reagent1", "reagent2"],
        "parameters": ["mass", "volume", "temp"],
        "defaults": {
            "mass": [0.5, 1.0, 2.0],
            "volume": [10, 15, 20, 50],
            "temp": [40, 60, 80]
        }
    },
    "solution_preparation": {
        "description": "配制溶液",
        "template": "将 {mass}g {reagent1} 溶解于 {volume}mL {reagent2} 中",
        "required_objects": ["reagent1", "reagent2", "container1"],
        "required_reagents": ["reagent1", "reagent2"],
        "parameters": ["mass", "volume"],
        "defaults": {
            "mass": [0.5, 1.0, 2.0, 5.0],
            "volume": [50, 100, 200, 500]
        }
    },
    "dilution": {
        "description": "稀释溶液",
        "template": "将 {volume1}mL {reagent1} 稀释到 {volume2}mL",
        "required_objects": ["reagent1", "container1", "volumetric_flask"],
        "required_reagents": ["reagent1"],
        "parameters": ["volume1", "volume2"],
        "defaults": {
            "volume1": [1, 5, 10],
            "volume2": [50, 100, 200]
        }
    },
    "titration": {
        "description": "滴定实验",
        "template": "用 {buret} 滴定 {volume1}mL {analyte}，以 {indicator} 为指示剂，滴定到终点",
        "required_objects": ["buret", "conical_flask", "reagent1", "reagent2"],
        "required_reagents": ["analyte", "titrant", "indicator"],
        "parameters": ["volume1"],
        "defaults": {
            "volume1": [10, 25, 50]
        }
    },
    "extraction": {
        "description": "萃取实验",
        "template": "用 {solvent}mL {reagent2} 萃取 {reagent1}，分液",
        "required_objects": ["separatory_funnel", "container1", "reagent1", "reagent2"],
        "required_reagents": ["reagent1", "solvent"],
        "parameters": ["volume"],
        "defaults": {
            "volume": [20, 50, 100]
        }
    },
    "crystallization": {
        "description": "结晶实验",
        "template": "加热溶解 {mass}g {reagent1} 于 {volume}mL {reagent2}，缓慢冷却结晶",
        "required_objects": ["heating_device", "container1", "reagent1", "reagent2"],
        "required_reagents": ["solute", "solvent"],
        "parameters": ["mass", "volume", "temp"],
        "defaults": {
            "mass": [5, 10, 20],
            "volume": [50, 100, 200],
            "temp": [60, 80, 100]
        }
    },
    "distillation": {
        "description": "蒸馏实验",
        "template": "蒸馏 {reagent1}，收集 {temp}°C 馏分",
        "required_objects": ["heating_device", "condenser", "receiver"],
        "required_reagents": ["reagent1"],
        "parameters": ["temp"],
        "defaults": {
            "temp": [78, 100, 118]
        }
    },
    "neutralization": {
        "description": "中和反应",
        "template": "将 {volume1}mL {acid} 与 {volume2}mL {base} 中和",
        "required_objects": ["beaker", "reagent1", "reagent2"],
        "required_reagents": ["acid", "base"],
        "parameters": ["volume1", "volume2"],
        "defaults": {
            "volume1": [10, 25, 50],
            "volume2": [10, 25, 50]
        }
    }
}


SCENE_GENERATION_PROMPT = """你是一个化学实验场景生成专家。请根据以下任务描述，生成结构化的场景配置文件 (JSON 格式)。

## 输入
任务类型: {task_type}
任务描述: {task_description}

## 可用资产库 (equipment_library.json)
{equipment_library_summary}

## 场景模板
{template_info}

## 输出要求
请直接输出 JSON 格式的场景配置，不要任何解释。

## 输出格式
{{
  "scene_id": "场景ID",
  "task_type": "任务类型",
  "description": "场景描述",
  "objects": {{
    "物体ID": {{
      "asset_id": "资产库中的ID",
      "name": "物体名称",
      "type": "glassware|equipment|reagent|tool",
      "parameters": {{}}
    }}
  }},
  "targets": {{
    "target_mass": 数值,
    "target_volume": 数值,
    "target_temp": 数值,
    "concentration": 数值
  }}
}}

注意：
1. 每个物体必须有唯一的 ID (如 flask_001, reagent_001)
2. 你只负责"选物"：为每个物体选对 asset_id（必须来自 equipment_library.json）
3. 不要输出 position / rotation —— 物体的位置和朝向由资产库的预设位姿自动决定，以保证场景可复现
4. parameters 包含任务相关参数 (如 target_mass, target_volume 等)
"""


def load_equipment_library() -> Dict[str, Any]:
    """加载设备资产库"""
    lib_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        "chem-asset",
        "config",
        "equipment_library.json"
    )
    with open(lib_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_template_info(task_type: str) -> str:
    """获取任务模板信息"""
    if task_type not in SCENE_TEMPLATE:
        available = ", ".join(SCENE_TEMPLATE.keys())
        raise ValueError(f"Unknown task type: {task_type}. Available: {available}")
    
    template = SCENE_TEMPLATE[task_type]
    return json.dumps(template, ensure_ascii=False, indent=2)


def summarize_equipment_library(library: Dict[str, Any]) -> str:
    """生成资产库摘要，供 LLM 使用"""
    summary = []
    
    skip_keys = {"_comment", "_version"}
    
    for category, items in library.items():
        if category in skip_keys:
            continue
        if not isinstance(items, dict):
            continue
        summary.append(f"\n### {category}")
        for item_id, item in items.items():
            name = item.get("name", item_id)
            props = item.get("properties", {})
            summary.append(f"- {item_id}: {name}")
            if props:
                summary.append(f"  属性: {props}")
    
    return "\n".join(summary)


def _flatten_asset_poses(library: Dict[str, Any]) -> Dict[str, tuple]:
    """跨类别扁平化资产库的预设位姿 → {asset_id: (default_position, default_orientation)}。"""
    poses: Dict[str, tuple] = {}
    for category, items in library.items():
        if category.startswith("_") or not isinstance(items, dict):
            continue
        for item_id, item in items.items():
            if not isinstance(item, dict):
                continue
            pose = (item.get("default_position"), item.get("default_orientation"))
            poses[item_id] = pose
            poses[item.get("id", item_id)] = pose
    return poses


class SceneGenerator:
    """场景生成器"""
    
    def __init__(self, mode: str = "local", api_url: str = None, api_key: str = None):
        """
        初始化场景生成器
        
        Args:
            mode: 运行模式 "local" | "dashscope"
            api_url: API 地址
            api_key: API Key
        """
        self.mode = mode
        self.api_url = api_url
        self.api_key = api_key
        self.equipment_library = load_equipment_library()
        self._asset_poses = _flatten_asset_poses(self.equipment_library)
    
    def generate(self, 
                 task_type: str, 
                 task_description: str = None,
                 **params) -> Dict[str, Any]:
        """
        生成场景配置
        
        Args:
            task_type: 任务类型 (如 nacl_dissolution)
            task_description: 任务描述 (可选)
            **params: 其他参数
            
        Returns:
            场景配置 dict
        """
        template = SCENE_TEMPLATE.get(task_type)
        if not template:
            raise ValueError(f"Unknown task type: {task_type}")
        
        if task_description is None:
            task_description = template["description"]
        
        template_info = get_template_info(task_type)
        equipment_summary = summarize_equipment_library(self.equipment_library)
        
        prompt = SCENE_GENERATION_PROMPT.format(
            task_type=task_type,
            task_description=task_description,
            equipment_library_summary=equipment_summary,
            template_info=template_info
        )
        
        if self.mode == "local":
            scene_config = self._generate_local(prompt)
        else:
            scene_config = self._generate_api(prompt)

        return self._apply_preset_layout(scene_config)

    def _apply_preset_layout(self, scene_config: Dict[str, Any]) -> Dict[str, Any]:
        """LLM 选物，配方定位：用资产库预设位姿覆盖每个物体的 position/rotation。

        LLM 只决定用哪些 asset_id；坐标一律取自 equipment_library.json 的
        default_position / default_orientation，保证场景可复现。库中无预设位姿的
        资产留空，由下游 spawn 时回退到默认网格。
        """
        objects = scene_config.get("objects", {})
        for obj in objects.values():
            if not isinstance(obj, dict):
                continue
            obj.pop("position", None)   # 丢弃 LLM 可能仍输出的坐标
            obj.pop("rotation", None)
            pos, orient = self._asset_poses.get(obj.get("asset_id"), (None, None))
            if pos is not None:
                obj["position"] = pos
            if orient is not None:
                obj["rotation"] = orient
        return scene_config
    
    def _generate_local(self, prompt: str) -> Dict[str, Any]:
        """使用本地 Transformers 模型生成"""
        from benchmark.sop_pipeline.llm_protocol_generator import _load_local_model
        
        model, processor = _load_local_model()
        
        messages = [
            {"role": "system", "content": "You are a chemical experiment scene generator. Output only JSON."},
            {"role": "user", "content": prompt}
        ]
        
        try:
            text = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=False
            )
        except TypeError:
            text = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False
            )

        inputs = processor(text, return_tensors="pt").to(model.device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=2048,
            do_sample=False,
            repetition_penalty=1.1,
        )
        
        response = processor.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        
        return self._parse_json(response)
    
    def _generate_api(self, prompt: str) -> Dict[str, Any]:
        """使用 API 生成"""
        import requests
        
        api_url = self.api_url or "https://dashscope.aliyuncs.com/compatible-mode/v1"
        model = "qwen-plus"
        
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
        }
        
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key or os.getenv('DASHSCOPE_API_KEY', 'EMPTY')}"
        }
        
        response = requests.post(api_url, headers=headers, json=payload, timeout=120)
        response.raise_for_status()
        result = response.json()
        
        content = result.get("choices", [{}])[0].get("message", {}).get("content", "")
        
        return self._parse_json(content)
    
    def _parse_json(self, content: str) -> Dict[str, Any]:
        """从输出中提取 JSON"""
        import re

        # 先剥离 <think>...</think> 块
        content_clean = re.sub(r'<think>[\s\S]*?</think>', '', content).strip()

        # 策略1：找 ```json ... ``` 或 ``` ... ``` 代码块（取最后一个）
        matches = re.findall(r'```(?:json)?\s*(\{[\s\S]*?\})\s*```', content_clean, re.DOTALL)
        for candidate in reversed(matches):
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue

        # 策略2：从头往后找，逐个尝试每个 { 开头的合法 JSON 块
        # thinking 已剥除，content_clean 的第一个 { 就是外层 JSON 的起点
        for m in re.finditer(r'\{', content_clean):
            candidate = content_clean[m.start():]
            depth = 0
            for i, ch in enumerate(candidate):
                if ch == '{':
                    depth += 1
                elif ch == '}':
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(candidate[:i + 1])
                        except json.JSONDecodeError:
                            break

        raise ValueError(f"Failed to parse JSON from LLM output: {content[:500]}")


def generate_scene(task_type: str, 
                   task_description: str = None,
                   mode: str = "local",
                   **params) -> Dict[str, Any]:
    """便捷函数：生成场景"""
    generator = SceneGenerator(mode=mode)
    return generator.generate(task_type, task_description, **params)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python scene_generator.py <task_type> [task_description]")
        print(f"Available task types: {', '.join(SCENE_TEMPLATE.keys())}")
        sys.exit(1)
    
    task_type = sys.argv[1]
    task_description = sys.argv[2] if len(sys.argv) > 2 else None
    
    print(f"Generating scene for: {task_type}")
    scene = generate_scene(task_type, task_description)
    print(json.dumps(scene, indent=2, ensure_ascii=False))
