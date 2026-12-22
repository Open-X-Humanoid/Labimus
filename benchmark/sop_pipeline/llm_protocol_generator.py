# release-contributor: 新增功能 - LLM Protocol 生成器
# 功能: 调用 Qwen3.5 将自然语言 SOP 转为 Protocol Spec (TOML 格式)
# 日期: 2026-03-27
# 支持两种方式: 1. 本地 Transformers (推荐) 2. DashScope API

import json
import requests
from typing import Dict, Any, Optional
import os


# ===== 使用方式说明 =====
"""
## 使用方式

### 方式一: 本地 Transformers (推荐，无需部署)
```python
from benchmark.sop_pipeline.llm_protocol_generator import LLMProtocolGenerator

# 使用本地模型（首次需要下载）
generator = LLMProtocolGenerator(mode="local")
config = generator.generate("将氯化钠（0.850 克）加入反应瓶中...")
```

### 方式二: 阿里云 DashScope API
```python
from benchmark.sop_pipeline.llm_protocol_generator import LLMProtocolGenerator

# 设置 API Key
os.environ["DASHSCOPE_API_KEY"] = "your-api-key"

# 使用 DashScope
generator = LLMProtocolGenerator(mode="dashscope")
config = generator.generate("将氯化钠（0.850 克）加入反应瓶中...")
```
"""


# 全局模型缓存
_model_cache = None
_processor_cache = None


def _load_local_model():
    """加载本地 Qwen3.5 模型"""
    global _model_cache, _processor_cache
    
    if _model_cache is not None:
        return _model_cache, _processor_cache
    
    print("📥 加载本地 Qwen3.5-4B 模型...")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    model_name = "Qwen/Qwen3.5-4B"
    
    _processor_cache = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    _model_cache = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True
    )
    
    print("✅ 本地模型加载完成")
    return _model_cache, _processor_cache


LLM_PROTOCOL_PROMPT = """你是一个化学实验任务解析专家和机器人操作任务规划专家。请根据以下详细的实验操作流程，生成结构化的 Protocol Spec (TOML 格式)。

## 背景
这是一个 SOP-aware Benchmark 系统，用于评测机器人执行化学实验操作的质量。
你需要将详细的实验操作步骤，拆解为可检测的步骤序列，并分配适当的权重。

## 字段说明
- name: 步骤唯一名称（snake_case）
- weight: 该步骤在总分中的权重，所有步骤权重之和必须 = 1.0
- check_prim: 固定填 ""，系统自动绑定
- preconditions: 前置步骤名称列表（可选）

## 对象-检测参数对照表（直接按此填写，不要自行推断）

| object_id                      | action_type  | check_method  | 必填额外字段                                                                                                                                          |
|-------------------------------|--------------|---------------|-----------------------------------------------------------------------------------------------------------------------------------------------------|
| electronic_balance_door_right | open_door    | joint_state   | threshold = 0.11                                                                                                                                    |
| electronic_balance_door_right | close_door   | joint_state   | threshold = -0.12                                                                                                                                   |
| tare_button                   | press        | joint_state   | threshold = -0.00065                                                                                                                                |
| weighing_pan                  | place        | inside        | target_prim = "/generated_scene/grabable_items/Electronic_balance_open_1", inside_tolerance = [-0.129, -0.0611, -0.07, -0.1877, -0.0611, -0.2], precision_threshold = 3.0, precision_unit = "mm" |
| weigh_boat                    | weigh        | weighed       | target_mass = X, tolerance = Y, precision_threshold = Y, precision_unit = "g"                                                                      |
| weigh_boat                    | transfer     | transferred   | （无额外字段）                                                                                                                                       |

**规则：**
- check_method = joint_state 时，threshold 必填，不得省略
- check_method = weighed 时，target_mass 和 tolerance 必填
- check_method = liquid_measured 时，target_volume 和 tolerance 必填
- check_method = heated_and_stirred 时，target_temp 必填
- 不要生成"等待读数稳定"之类无实际检测方式的步骤
- 不要使用对照表之外的 object_id

## 样例

输入：打开天平门，放入称量舟，关门，去皮，开门后称量 1.5g 氯化钠

输出：
```toml
[protocol]
task_name = "solid_weigh_example"
experiment_type = "solid_weighing"

[[protocol.steps]]
name = "open_balance_door"
weight = 0.10
check_method = "joint_state"
action_type = "open_door"
object_id = "electronic_balance_door_right"
check_prim = ""
threshold = 0.11

[[protocol.steps]]
name = "place_weigh_boat"
weight = 0.20
check_method = "inside"
action_type = "place"
object_id = "weighing_pan"
check_prim = ""
target_prim = "/generated_scene/grabable_items/Electronic_balance_open_1"
inside_tolerance = [-0.129, -0.0611, -0.07, -0.1877, -0.0611, -0.2]
precision_threshold = 3.0
precision_unit = "mm"
preconditions = ["open_balance_door"]

[[protocol.steps]]
name = "close_balance_door"
weight = 0.10
check_method = "joint_state"
action_type = "close_door"
object_id = "electronic_balance_door_right"
check_prim = ""
threshold = -0.12
preconditions = ["place_weigh_boat"]

[[protocol.steps]]
name = "press_tare"
weight = 0.15
check_method = "joint_state"
action_type = "press"
object_id = "tare_button"
check_prim = ""
threshold = -0.00065
preconditions = ["close_balance_door"]

[[protocol.steps]]
name = "open_balance_door_2"
weight = 0.10
check_method = "joint_state"
action_type = "open_door"
object_id = "electronic_balance_door_right"
check_prim = ""
threshold = 0.11
preconditions = ["press_tare"]

[[protocol.steps]]
name = "weigh_salt"
weight = 0.35
check_method = "weighed"
action_type = "weigh"
object_id = "weigh_boat"
check_prim = ""
target_mass = 1.5
tolerance = 0.01
precision_threshold = 0.01
precision_unit = "g"
preconditions = ["open_balance_door_2"]

[protocol.ordering]
required_sequence = ["open_balance_door", "place_weigh_boat", "close_balance_door", "press_tare", "open_balance_door_2", "weigh_salt"]
```

## 输入：
{sop_input}

## 输出（只输出 TOML 代码块，不要任何解释）：
```toml
"""


class LLMProtocolGenerator:
    """LLM Protocol 生成器
    
    支持两种部署方式：
    1. 本地 Transformers: mode="local" (推荐，无需部署)
    2. 阿里云 DashScope: mode="dashscope"
    """
    
    # 默认配置
    DEFAULT_API_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    DEFAULT_MODEL = "qwen-plus"
    LOCAL_MODEL = "Qwen/Qwen3.5-4B"
    
    def __init__(self, 
                 mode: str = "local",
                 api_url: str = None,
                 model: str = None,
                 api_key: str = None):
        """
        初始化
        
        Args:
            mode: 运行模式 "local" | "dashscope"
            api_url: API 地址（仅 dashscope 模式使用）
            model: 模型名称
            api_key: API Key（仅 dashscope 模式使用）
        """
        import os
        self.mode = mode
        
        if mode == "local":
            # 本地 Transformers 模式
            self.api_url = None
            self.model = self.LOCAL_MODEL
            self.api_key = None
        elif mode == "dashscope":
            # DashScope API 模式
            self.api_url = api_url or self.DEFAULT_API_URL
            self.model = model or self.DEFAULT_MODEL
            self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY", "EMPTY")
        else:
            raise ValueError(f"Unknown mode: {mode}. Supported modes: 'local', 'dashscope'")
    
    def generate(self, sop_text: str) -> Dict[str, Any]:
        """调用 LLM 生成 Protocol Spec
        
        Args:
            sop_text: 自然语言 SOP
            
        Returns:
            解析后的 Protocol 配置 dict
        """
        prompt = LLM_PROTOCOL_PROMPT.format(sop_input=sop_text)
        
        if self.mode == "local":
            # 使用本地 Transformers 模型
            return self._generate_local(prompt)
        else:
            # 使用 DashScope API
            return self._generate_api(prompt)
    
    def _generate_local(self, prompt: str) -> Dict[str, Any]:
        """使用本地 Transformers 模型生成"""
        model, processor = _load_local_model()
        
        messages = [
            {"role": "system", "content": "You are a helpful assistant. Output only the requested format, no explanations, no thinking process."},
            {"role": "user", "content": prompt}
        ]
        
        # 生成（关闭 thinking 模式，避免推理过程污染 TOML 提取）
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
        
        toml_content = self._extract_toml(response)
        
        print(f"\n===== LLM 输出 =====\n{response[:2000]}")
        print(f"\n===== 提取的 TOML =====\n{toml_content[:1000]}")
        
        import tomli as tomllib
        protocol_config = tomllib.loads(toml_content)
        
        return protocol_config
    
    def _generate_api(self, prompt: str) -> Dict[str, Any]:
        """使用 DashScope API 生成"""
        import requests
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.1,
        }
        
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        try:
            response = requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=120
            )
            response.raise_for_status()
            result = response.json()
            
            content = result.get("choices", [{}])[0].get("message", {}).get("content", "")
            
            toml_content = self._extract_toml(content)
            
            import tomli as tomllib
            protocol_config = tomllib.loads(toml_content)
            
            return protocol_config
            
        except Exception as e:
            raise RuntimeError(f"LLM Protocol generation failed: {e}")
    
    def _extract_toml(self, content: str) -> str:
        """从 LLM 输出中提取 TOML 部分"""
        import re

        # 先剥离 <think>...</think> 块（Qwen thinking mode 残留）
        content_clean = re.sub(r'<think>[\s\S]*?</think>', '', content).strip()

        # 策略1：找 ```toml ... ``` 代码块（取最后一个，跳过样例中的）
        matches = re.findall(r'```toml\s*(.*?)\s*```', content_clean, re.DOTALL)
        for toml_text in reversed(matches):
            toml_text = toml_text.strip()
            if toml_text.startswith('[protocol]'):
                return toml_text

        # 策略2：找裸 [protocol] 开头的 TOML 块（到下一个 ``` 或末尾）
        match = re.search(r'(\[protocol\][\s\S]*?)(?:```|$)', content_clean, re.DOTALL)
        if match:
            return match.group(1).strip()

        # 策略3：从原始 content（含 think 块）再找一次 [protocol]
        match = re.search(r'(\[protocol\][\s\S]*?)(?:```|$)', content, re.DOTALL)
        if match:
            return match.group(1).strip()

        raise ValueError(
            f"Cannot extract TOML from LLM output. "
            f"First 500 chars:\n{content[:500]}"
        )


def generate_protocol(sop_text: str, 
                     api_url: str = "http://localhost:8000/v1/chat/completions",
                     model: str = "qwen-plus") -> Dict[str, Any]:
    """便捷函数：生成 Protocol"""
    generator = LLMProtocolGenerator(api_url=api_url, model=model)
    return generator.generate(sop_text)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python llm_protocol_generator.py \"自然语言 SOP\"")
        sys.exit(1)
    
    sop_text = sys.argv[1]
    
    print(f"Generating protocol for: {sop_text}")
    config = generate_protocol(sop_text)
    print(json.dumps(config, indent=2, ensure_ascii=False))
