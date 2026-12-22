"""场景组装器（Approach A）

读取 scene_recipes.json，将物体 USD 按记录的位置/朝向写入新的 USD 场景文件。
输出文件命名为 sop_{task_name}.usd，放在对应 lab 场景目录下。

用法:
  python3 -m benchmark.sop_pipeline.scene_assembler solid_weighing_nacl solid_weighing
  # → <scene dir>/sop_solid_weighing_nacl.usd

  from benchmark.sop_pipeline.scene_assembler import assemble_scene
  usd_path = assemble_scene("solid_weighing_nacl", "solid_weighing")
"""

import os
import json

try:
    from pxr import Usd, UsdGeom, Gf, Sdf
    HAS_PXR = True
except ImportError:
    HAS_PXR = False

BENCHMARK_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
RECIPES_PATH = os.path.join(os.path.dirname(__file__), "scene_recipes.json")


def load_recipes() -> dict:
    with open(RECIPES_PATH, encoding="utf-8") as f:
        return json.load(f)


def assemble_scene(task_name: str, experiment_type: str, dry_run: bool = False) -> str:
    """
    根据 experiment_type 查找 recipe，组装场景 USD。

    Args:
        task_name:        任务名，用于输出文件名（sop_{task_name}.usd）
        experiment_type:  scene_recipes.json 中的 key（如 "solid_weighing"）
        dry_run:          True 时只打印不写文件

    Returns:
        生成的 USD 文件绝对路径
    """
    if not HAS_PXR:
        raise ImportError("pxr (OpenUSD) 未安装，无法组装场景。请在 Isaac Sim 环境下运行。")

    recipes = load_recipes()
    if experiment_type not in recipes:
        available = [k for k in recipes if not k.startswith("_")]
        raise ValueError(f"未知实验类型: {experiment_type}，可用: {available}")

    recipe = recipes[experiment_type]
    usd_dir = os.path.join(BENCHMARK_ROOT, recipe["usd_dir"])
    out_path = os.path.join(usd_dir, f"sop_{task_name}.usd")

    print(f"[scene_assembler] 实验类型: {experiment_type}  ({recipe['description']})")
    print(f"[scene_assembler] 基础场景: {usd_dir}")
    print(f"[scene_assembler] 输出路径: {out_path}")
    print(f"[scene_assembler] 物体数量: {len(recipe['objects'])}")

    if dry_run:
        print("[scene_assembler] dry-run 模式，不写文件")
        for obj in recipe["objects"]:
            print(f"  + {obj['prim_path']}  pos={obj['pos']}  ref={obj['usd_ref']}")
        return out_path

    # 找到 base lab 场景里的某个原始 USD，用它的 sublayers 作为参考
    # 复用同目录下第一个原始场景 USD（非 sop_ 开头）的 sublayer 结构
    base_usd = _find_base_usd(usd_dir)
    print(f"[scene_assembler] 参考原始场景: {os.path.basename(base_usd)}")

    stage = Usd.Stage.Open(base_usd)

    # 在已有 stage 上修改 grabable_items：移除原有物体，添加 recipe 中的物体
    grabable_root = stage.GetPrimAtPath("/generated_scene/grabable_items")
    if not grabable_root:
        grabable_root = stage.DefinePrim("/generated_scene/grabable_items", "Xform")

    # 移除所有现有子 prim
    for child in list(grabable_root.GetChildren()):
        stage.RemovePrim(child.GetPath())

    # 按 recipe 添加物体
    for obj in recipe["objects"]:
        prim_path = Sdf.Path(obj["prim_path"])
        prim = stage.DefinePrim(prim_path, "Xform")

        # 添加 USD reference
        prim.GetReferences().AddReference(obj["usd_ref"])

        # 设置位置
        xformable = UsdGeom.Xformable(prim)
        pos = obj["pos"]
        translate_op = xformable.AddTranslateOp()
        translate_op.Set(Gf.Vec3d(pos[0], pos[1], pos[2]))

        # 设置朝向（四元数 [x, y, z, w]）
        orient = obj["orient"]
        orient_op = xformable.AddOrientOp()
        orient_op.Set(Gf.Quatf(orient[3], Gf.Vec3f(orient[0], orient[1], orient[2])))

        print(f"  + {obj['prim_name']}  pos={pos}")

    # 保存为新文件
    stage.GetRootLayer().Export(out_path)
    print(f"[scene_assembler] 已写出: {out_path}")
    return out_path


def _find_base_usd(usd_dir: str) -> str:
    """找目录下第一个非 sop_ 开头的 .usd 文件"""
    for fname in sorted(os.listdir(usd_dir)):
        if fname.endswith(".usd") and not fname.startswith("sop_"):
            return os.path.join(usd_dir, fname)
    raise FileNotFoundError(f"在 {usd_dir} 中未找到原始 USD 文件")


def list_recipes() -> dict:
    """列出所有可用实验类型"""
    recipes = load_recipes()
    return {k: v["description"] for k, v in recipes.items() if not k.startswith("_")}


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("用法: python3 scene_assembler.py <task_name> <experiment_type> [--dry-run]")
        print("\n可用实验类型:")
        for k, desc in list_recipes().items():
            print(f"  {k}: {desc}")
        sys.exit(1)

    task_name = sys.argv[1]
    experiment_type = sys.argv[2]
    dry = "--dry-run" in sys.argv

    result = assemble_scene(task_name, experiment_type, dry_run=dry)
    print(f"\n输出: {result}")
