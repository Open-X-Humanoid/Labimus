"""Sourced laboratory appearances. USD imports are lazy; selection is CPU-only.

Authoring is isolated in one disposable session sublayer. Mesh signatures prevent
stale hood face masks from recoloring the shell after an asset revision.
"""
from __future__ import annotations
import hashlib
import json
from numbers import Integral
from pathlib import Path
import random
import uuid

DATA = Path(__file__).with_name('materials')
ROOT = '/World/envs/env_0/generated_scene'
SURFACES = {
    'operation': {
        'table': ['table_1/E_workbench_1/E_tabletop_44/P_8943ec442e2c469c/mesh'],
        'wall': ['chemistry_lab_room/E_body_1/'+p for p in (
            'E_wall001_3/P_4aff4a872a6ff42a/mesh',
            'E_wall_2/P_98cadd264f5f42a/mesh',
            'E_wall_11/P_7c17bb5abb93f42a/mesh')],
    },
    'hood': {'table': ['table_2/E_body_1/E_tabletop_9/P_3fba6799cd493320'], 'wall': []},
}


def load_catalog():
    return json.loads((DATA/'catalog.json').read_text())


def mesh_signature(mesh):
    data = {'points': [list(p) for p in mesh.GetPointsAttr().Get()],
            'counts': list(mesh.GetFaceVertexCountsAttr().Get()),
            'indices': list(mesh.GetFaceVertexIndicesAttr().Get())}
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class MaterialSelector:
    def __init__(self, workspace, seed=0):
        catalog = load_catalog()
        if workspace not in catalog['workspaces']:
            raise ValueError(f'Unknown material workspace: {workspace}')
        self.workspace = workspace
        self.pool = catalog['workspaces'][workspace]
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.hashes = {name+'_sha256': hashlib.sha256((DATA/file).read_bytes()).hexdigest()
                       for name, file in [('catalog','catalog.json'), ('shader','LabMaterial.mdl'),
                                          ('hood_faces','hood_faces.json')]}

    def preset(self, table_index, wall_index):
        for key, value in [('table',table_index), ('wall',wall_index)]:
            if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value < len(self.pool[key]):
                raise ValueError(f'{key} index out of range: {value}')
        return dict(profile='lab_v1', workspace=self.workspace, seed=self.seed,
                    table_index=int(table_index), wall_index=int(wall_index),
                    table_id=self.pool['table'][table_index]['id'],
                    wall_id=self.pool['wall'][wall_index]['id'], **self.hashes)

    def sample(self):
        return self.preset(self.rng.randrange(len(self.pool['table'])),
                           self.rng.randrange(len(self.pool['wall'])))


class LabMaterialController:
    def __init__(self, stage, config, seed=0):
        from pxr import Sdf, UsdGeom, UsdShade
        self.stage = stage
        self.selector = MaterialSelector(config.get('workspace'), seed)
        self.fixed = config.get('preset')
        if self.fixed is not None:
            if len(self.fixed) != 2:
                raise ValueError('preset must contain table and wall indices')
            self.selector.preset(*self.fixed)
        self.targets = []
        root = config.get('root', ROOT).rstrip('/')
        for kind, paths in SURFACES[self.selector.workspace].items():
            self.targets.extend((kind, root+'/'+p, None) for p in paths)
        if self.selector.workspace == 'hood':
            for entry in json.loads((DATA/'hood_faces.json').read_text())['meshes']:
                path = root+'/'+entry['path']
                prim = stage.GetPrimAtPath(path)
                if not prim or not prim.IsA(UsdGeom.Mesh):
                    raise ValueError(f'Missing hood mesh: {path}')
                if mesh_signature(UsdGeom.Mesh(prim)) != entry['mesh_sha256']:
                    raise ValueError(f'Hood topology/points changed; revalidate face mask: {path}')
                self.targets.append(('wall', path, entry['faces']))
        # Validate everything before writing any layer or binding.
        for _, path, _ in self.targets:
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.IsA(UsdGeom.Mesh):
                raise ValueError(f'Missing material target Mesh: {path}')
            if UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets():
                raise ValueError(f'Existing material subsets require review: {path}')
            for ancestor in self._ancestors(prim):
                for rel in ancestor.GetRelationships():
                    if rel.GetName().startswith('material:binding') and (
                        ':collection:' in rel.GetName() or
                        (ancestor != prim and UsdShade.MaterialBindingAPI.GetMaterialBindingStrength(rel)
                         == UsdShade.Tokens.strongerThanDescendants)):
                        raise ValueError(f'Unsupported ancestor/collection binding: {rel.GetPath()}')
        self.layer = Sdf.Layer.CreateAnonymous('lab_materials')
        self.session = stage.GetSessionLayer()
        self.session.subLayerPaths = [self.layer.identifier]+list(self.session.subLayerPaths)
        self.looks = '/World/Looks/LabMaterials/m_'+uuid.uuid4().hex
        self.target_paths = []
        self.last_selection = None
        try:
            from pxr import Usd
            with Usd.EditContext(stage, self.layer):
                for kind, path, faces in self.targets:
                    prim = stage.GetPrimAtPath(path)
                    if faces is not None:
                        prim = UsdGeom.Subset.CreateGeomSubset(
                            UsdGeom.Mesh(prim), 'lab_inner_faces', UsdGeom.Tokens.face,
                            faces, 'materialBind', UsdGeom.Tokens.nonOverlapping).GetPrim()
                    self.target_paths.append(str(prim.GetPath()))
        except Exception:
            self.restore()
            raise

    @staticmethod
    def _ancestors(prim):
        while prim and not prim.IsPseudoRoot():
            yield prim
            prim = prim.GetParent()

    def _material(self, kind, index):
        from pxr import UsdShade, Sdf, Gf
        item = self.selector.pool[kind][index]
        path = self.looks+'/'+item['id']
        material = UsdShade.Material.Get(self.stage, path)
        if material:
            return material
        material = UsdShade.Material.Define(self.stage, path)
        shader = UsdShade.Shader.Define(self.stage, path+'/Shader')
        shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        shader.SetSourceAsset(Sdf.AssetPath(str(DATA/'LabMaterial.mdl')), 'mdl')
        shader.SetSourceAssetSubIdentifier('LabMaterial', 'mdl')
        shader.CreateOutput('out', Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput('mdl').ConnectToSource(shader.ConnectableAPI(), 'out')
        shader.CreateInput('base_color', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*item['base_color']))
        for key in ('roughness','metalness','grain'):
            shader.CreateInput(key, Sdf.ValueTypeNames.Float).Set(item[key])
        shader.CreateInput('pattern', Sdf.ValueTypeNames.Int).Set(item['pattern'])
        return material

    def apply_preset(self, table_index, wall_index):
        from pxr import Usd, UsdShade
        if self.layer.identifier not in self.session.subLayerPaths:
            raise RuntimeError('Material controller has been restored; create a new controller')
        choice = self.selector.preset(table_index, wall_index)
        try:
            with Usd.EditContext(self.stage, self.layer):
                mats = {'table': self._material('table',table_index), 'wall': self._material('wall',wall_index)}
                for (kind, _, _), path in zip(self.targets, self.target_paths):
                    api = UsdShade.MaterialBindingAPI.Apply(self.stage.GetPrimAtPath(path))
                    api.Bind(mats[kind])
                    if api.ComputeBoundMaterial()[0].GetPath() != mats[kind].GetPath():
                        raise ValueError(f'Material binding was overridden: {path}')
        except Exception:
            self.restore()
            raise
        self.last_selection = choice
        return dict(choice)

    def apply(self):
        choice = self.selector.preset(*self.fixed) if self.fixed is not None else self.selector.sample()
        return self.apply_preset(choice['table_index'], choice['wall_index'])

    def restore(self):
        self.session.subLayerPaths = [p for p in self.session.subLayerPaths if p != self.layer.identifier]
        self.last_selection = None


def add_material_arguments(parser):
    parser.add_argument('--material_profile', choices=['legacy','lab_v1'], default='legacy')
    parser.add_argument('--material_workspace', choices=['operation','hood'], default=None,
                        help='Required for lab_v1; select the task workspace explicitly.')
    parser.add_argument('--material_preset', nargs=2, type=int, metavar=('TABLE','WALL'), default=None,
                        help='Zero-based fixed indices; omit for per-reset seeded sampling.')


def texture_options(args):
    profile = getattr(args, 'material_profile', 'legacy')
    workspace = getattr(args, 'material_workspace', None)
    preset = getattr(args, 'material_preset', None)
    if profile == 'legacy':
        if workspace is not None or preset is not None:
            raise ValueError('material_workspace/preset require material_profile=lab_v1')
        return None
    if profile != 'lab_v1' or 'D' not in getattr(args, 'conditions', []):
        raise ValueError('lab_v1 requires condition D')
    selector = MaterialSelector(workspace)
    if preset is not None:
        selector.preset(*preset)
    return dict(profile=profile, workspace=workspace, preset=preset, **selector.hashes)
