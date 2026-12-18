"""Production Isaac Sim 4.5 RTX PBR & PhysX TGS Tabletop Environment for PiPER + Fuyao Bracket.

Features:
- Builds the OpenUSD stage ONCE at `__init__`; fast `reset()` reuses the stage via `omni.physics.tensors`.
- Photorealistic RTX PBR tabletop workshop (textured workbench with 5 switchable UV-mapped procedural
  materials, studio walls/floor, target placement mat, pre-spawned visual distractors, DomeLight +
  3 RectLight softboxes with full visual Domain Randomization).
- Full-CAD 8-material Fuyao bracket from `fuyao_isaacsim/assets/parts/bracket.npz` with authentic PBR
  materials + exact 228 analytical PhysX collision boxes from `bracket_colored.urdf` + exact mass/CoM/inertia.
- Exact stock AgileX PiPER articulation (`link0..link6`, `gripper_base`, `link7`, `link8`) with
  realistic high-friction fingertip clamping pads (zero welding/constraints, pure PhysX TGS frictional pinch!).
- Dual RTX cameras (`CamOverhead` 192x192 + `CamWrist` 192x192 mounted on `link6`) + optional lazy
  `CamOverview` (480x360) via `omni.replicator.core`.
- Exact `(obs, reward, terminated, truncated, info)` contract matching `env/tabletop_env.py`.
- Zero `cv2` imports inside the Isaac Sim process (PIL + NumPy only).
"""
from __future__ import annotations

import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from configs.config import (
    ASSET_META_JSON,
    ASSETS_DIR,
    BRACKET_URDF,
    DRConfig,
    SIM_WORKSPACE,
    SRC_BRACKET_NPZ,
    SRC_PIPER_DIR,
    SimConfig,
)
from env.piper_ik_numpy import PiperNumpyIK, rotmat_to_rot6d

SRC_PIPER_VISUAL_NPZ = SIM_WORKSPACE / "fuyao_isaacsim" / "assets" / "piper" / "visual.npz"
SRC_PIPER_URDF = SRC_PIPER_DIR / "urdf" / "piper_description.urdf"

_SINGLETON_APP = None


def launch_isaac_app():
    """Launch headless Isaac Sim 4.5 Kit app with cameras enabled (singleton per process)."""
    global _SINGLETON_APP
    if _SINGLETON_APP is not None:
        return _SINGLETON_APP

    # Critical local Windows/RTX constraint: disable triton before AppLauncher & never import cv2
    sys.modules["triton"] = None
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=True, enable_cameras=True)
    app = launcher.app

    import carb
    from isaacsim.core.utils.extensions import enable_extension

    for ext in ("isaacsim.sensors.camera",):
        enable_extension(ext)
        app.update()

    settings = carb.settings.get_settings()
    for key, val in {
        "/rtx/translucency/enabled": True,
        "/rtx/reflections/enabled": True,
        "/rtx/shadows/enabled": True,
        "/rtx/indirectDiffuse/enabled": True,
        # Spatial FXAA (op=2) at native full resolution: eliminates both DLSS 96x96 blur and TAA motion ghosting!
        "/rtx/post/aa/op": 2,
        "/rtx/post/dlss/execMode": 2,
        "/physics/updateToUsd": True,
        "/physics/updateVelocitiesToUsd": False,
    }.items():
        settings.set(key, val)

    _SINGLETON_APP = app
    return app


# --- Pure-NumPy / USD transform helpers ---
def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-12)


def _frame(xyz=(0.0, 0.0, 0.0), R: Optional[np.ndarray] = None) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    if R is not None:
        T[:3, :3] = R
    T[:3, 3] = xyz
    return T


def _rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _cam_view_matrix(eye, aim, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """OpenUSD camera transform (camera looks along -Z, +Y up, +X right)."""
    eye_v = np.asarray(eye, dtype=np.float64)
    aim_v = np.asarray(aim, dtype=np.float64)
    up_v = np.asarray(up, dtype=np.float64)
    w = _unit(eye_v - aim_v)
    u = _unit(np.cross(up_v, w))
    v = np.cross(w, u)
    return _frame(eye_v, np.column_stack([u, v, w]))


def _mat_to_quatf(R: np.ndarray):
    from pxr import Gf

    q_xyzw = Rotation.from_matrix(R).as_quat()
    return Gf.Quatf(float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))


def _set_xform_ops(ops, T: np.ndarray):
    from pxr import Gf

    ops[0].Set(Gf.Vec3d(float(T[0, 3]), float(T[1, 3]), float(T[2, 3])))
    ops[1].Set(_mat_to_quatf(T[:3, :3]))


def _add_xform_ops(xformable, T: np.ndarray):
    ops = (xformable.AddTranslateOp(), xformable.AddOrientOp())
    _set_xform_ops(ops, T)
    return ops


def _populate_tri_mesh(mesh_prim, tris: np.ndarray):
    """Populate a UsdGeom.Mesh from (N, 3, 3) triangle array with crisp per-face normals."""
    from pxr import Vt

    pts = np.ascontiguousarray(tris, dtype=np.float32).reshape(-1, 3)
    n_verts = len(pts)
    n_tris = n_verts // 3
    mesh_prim.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
    mesh_prim.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(n_tris, 3, dtype=np.int32)))
    mesh_prim.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(n_verts, dtype=np.int32)))
    mesh_prim.CreateSubdivisionSchemeAttr("none")
    mesh_prim.CreateDoubleSidedAttr(True)

    p = pts.reshape(n_tris, 3, 3)
    nrm = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    nrm /= np.maximum(1e-12, np.linalg.norm(nrm, axis=1, keepdims=True))
    mesh_prim.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(nrm, dtype=np.float32)))
    mesh_prim.SetNormalsInterpolation("uniform")


# Authentic PBR materials for all 8 CAD submeshes of the Fuyao bracket (matching real photos)
BRACKET_PBR_SPEC: Dict[str, Tuple[str, Tuple[float, float, float], float, float]] = {
    "PA • charcoal | fine grain": ("pa_charcoal", (0.052, 0.056, 0.062), 0.05, 0.46),
    "Smooth tool finish": ("smooth_finish", (0.072, 0.078, 0.086), 0.08, 0.25),
    "Insert | nickel": ("insert_nickel", (0.76, 0.79, 0.83), 0.88, 0.20),
    "Inspection • ivory": ("inspect_ivory", (0.90, 0.86, 0.74), 0.02, 0.34),
    "Inspection • teal": ("inspect_teal", (0.06, 0.62, 0.58), 0.05, 0.28),
    "Tool impression": ("tool_impression", (0.034, 0.037, 0.042), 0.04, 0.56),
    "Heat stake": ("heat_stake", (0.034, 0.037, 0.042), 0.04, 0.56),
    "Pad | felt": ("pad_felt", (0.58, 0.57, 0.54), 0.00, 0.78),
}


class _RTXCamera:
    """Thin wrapper around an omni.replicator RenderProduct + RGB annotator."""

    def __init__(self, cam_path: str, width: int, height: int):
        import omni.replicator.core as rep

        self.cam_path = cam_path
        self.width = int(width)
        self.height = int(height)
        self.rp = rep.create.render_product(cam_path, (self.width, self.height))
        self.rgb_ann = rep.AnnotatorRegistry.get_annotator("rgb")
        self.rgb_ann.attach([self.rp.path])

    def read_rgb(self) -> np.ndarray:
        raw = self.rgb_ann.get_data()
        if raw is None or getattr(raw, "size", 0) == 0:
            return np.zeros((self.height, self.width, 3), dtype=np.uint8)
        arr = np.asarray(raw)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            return np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)
        return np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def close(self):
        try:
            self.rgb_ann.detach([self.rp.path])
        except Exception:
            pass
        try:
            self.rp.destroy()
        except Exception:
            pass


class IsaacPiperBracketEnv:
    """High-fidelity Isaac Sim 4.5 RTX PBR + PhysX TGS tabletop environment for PiPER + Fuyao Bracket."""

    def __init__(
        self,
        sim_cfg: Optional[SimConfig] = None,
        dr_cfg: Optional[DRConfig] = None,
        app=None,
        seed: int = 0,
        enable_overview: bool = False,
        render_ticks: int = 2,
    ):
        self.sim_cfg = sim_cfg or SimConfig()
        self.dr_cfg = dr_cfg or DRConfig()
        self.rng = np.random.default_rng(seed)
        self.enable_overview = bool(enable_overview)
        self.render_ticks = int(max(1, render_ticks))

        for req in (BRACKET_URDF, ASSET_META_JSON, SRC_BRACKET_NPZ, SRC_PIPER_VISUAL_NPZ, SRC_PIPER_URDF):
            if not req.exists():
                raise FileNotFoundError(f"Required asset missing: {req}")

        meta = json.loads(ASSET_META_JSON.read_text(encoding="utf-8"))
        self.com_local = np.array(meta["com"], dtype=np.float64)
        self.inertia_diag = np.array(meta["inertia_diag"], dtype=np.float64)
        self.hull_vertices = np.array(meta["hull_vertices"], dtype=np.float64)
        self.base_mass = float(meta["mass"])
        self.visual_shapes_meta = meta["visual_shapes"]

        # Launch or reuse Kit app
        self.app = app if app is not None else launch_isaac_app()

        # Pure-NumPy exact FK/IK solver (zero PyBullet/Kit dependency)
        self.ik = PiperNumpyIK(tcp_z=self.sim_cfg.tcp_z, urdf_path=SRC_PIPER_URDF)
        self.arm_ll = self.ik.arm_ll.copy()
        self.arm_ul = self.ik.arm_ul.copy()

        self.dt = 1.0 / float(self.sim_cfg.physics_hz)
        self.substeps = self.sim_cfg.physics_hz // self.sim_cfg.control_hz
        self.sim_time = 0.0

        # Build the OpenUSD stage ONCE
        self._build_stage()

        # Set up cameras & Replicator render products (set spatial FXAA before creating render products)
        import carb

        carb.settings.get_settings().set_int("/rtx/post/aa/op", 2)
        sz = self.sim_cfg.img_size
        self.cam_ov = _RTXCamera("/World/CamOverhead", sz, sz)
        self.cam_wr = _RTXCamera("/World/PiPER/link6/CamWrist", sz, sz)
        self.cam_overview: Optional[_RTXCamera] = None
        if self.enable_overview:
            self.cam_overview = _RTXCamera("/World/CamOverview", 480, 360)

        # Initialize PhysX simulation & tensor views
        import carb
        import omni.physics.tensors as tensors
        import omni.physx
        import omni.timeline

        self.timeline = omni.timeline.get_timeline_interface()
        self.phys = omni.physx.get_physx_interface()
        self.engine = omni.physx.get_physx_simulation_interface()
        self.carb_settings = carb.settings.get_settings()

        # Contact tracking (updated on every PhysX substep via callback)
        self._substep_contacts: Dict[Tuple[str, str], float] = {}
        self._contact_sub = self.engine.subscribe_contact_report_events(self._on_contact_report)

        self.timeline.play()
        # Re-assert native-res FXAA (op=2) after render_product & timeline init (zero DLSS blur, zero TAA ghosting!)
        self.carb_settings.set_int("/rtx/post/aa/op", 2)
        for _ in range(4):
            self.app.update()
        # Disable Kit auto-stepping so app.update() ONLY renders while we step PhysX manually at 240 Hz
        self.carb_settings.set_bool("/app/player/playSimulations", False)

        self.tensors = tensors.create_simulation_view("numpy")
        self.tensors.set_subspace_roots("/")

        self.arm_view = self.tensors.create_articulation_view("/World/PiPER")
        if self.arm_view.count != 1:
            raise RuntimeError(f"PhysX articulation /World/PiPER not found (count={self.arm_view.count})")

        self.bracket_view = self.tensors.create_rigid_body_view("/World/Bracket")
        if self.bracket_view.count != 1:
            raise RuntimeError(f"PhysX rigid body /World/Bracket not found (count={self.bracket_view.count})")

        dof_names = list(self.arm_view.shared_metatype.dof_names)
        self.n_dofs = len(dof_names)
        self.arm_dof_ids = [dof_names.index(f"joint{i}") for i in range(1, 7)]
        self.j7_dof_id = dof_names.index("joint7")
        self.j8_dof_id = dof_names.index("joint8")
        self._idx0 = np.array([0], dtype=np.int32)

        # Nominal drive parameters stored for DR scaling
        self._nom_arm_stiffness = np.array([650.0, 950.0, 720.0, 260.0, 260.0, 140.0], dtype=np.float32)
        self._nom_arm_damping = np.array([18.0, 28.0, 22.0, 8.0, 7.5, 4.0], dtype=np.float32)
        self._nom_arm_max_force = np.full(6, float(self.sim_cfg.nominal_arm_force), dtype=np.float32)
        self._nom_grip_stiffness = 12000.0
        self._nom_grip_damping = 140.0
        self._nom_grip_force = 35.0

        # Episode state
        self.step_count: int = 0
        self.start_face: str = "-Z"
        self.ep_place_center = np.array(self.sim_cfg.place_center, dtype=np.float64)
        self.prev_q_cmd = np.array(self.sim_cfg.q_home, dtype=np.float64)
        self.prev_grip_cmd = 1.0
        self.delayed_action: Optional[Tuple[np.ndarray, float]] = None

        self.ep_grip_force = float(self.sim_cfg.nominal_grip_force)
        self.ep_q_bias = np.zeros(6, dtype=np.float64)
        self.ep_ov_eye = np.array(self.sim_cfg.overhead_eye, dtype=np.float64)
        self.ep_ov_tgt = np.array(self.sim_cfg.overhead_target, dtype=np.float64)
        self.ep_ov_fov = float(self.sim_cfg.overhead_fov)
        self.ep_wr_eye = np.array(self.sim_cfg.wrist_local_eye, dtype=np.float64)
        self.ep_wr_tgt = np.array(self.sim_cfg.wrist_local_target, dtype=np.float64)
        self.ep_wr_fov = float(self.sim_cfg.wrist_fov)

        self.ever_lifted = False
        self.ever_flipped_up = False
        self.had_dropped = False
        self.table_hit_count = 0
        self._last_f_l7 = 0.0
        self._last_f_l8 = 0.0
        self._last_table_hits = 0
        self._closed = False

    # ------------------------------------------------------------------
    # Stage Construction (RUN ONCE AT __init__)
    # ------------------------------------------------------------------
    def _make_pbr_mat(
        self,
        path: str,
        diffuse: Tuple[float, float, float],
        metallic: float,
        roughness: float,
        opacity: float = 1.0,
    ):
        from pxr import Gf, Sdf, UsdShade as S

        mat = S.Material.Define(self.stage, path)
        sh = S.Shader.Define(self.stage, mat.GetPath().AppendChild("shader"))
        sh.CreateIdAttr("UsdPreviewSurface")
        ty = Sdf.ValueTypeNames
        sh.CreateInput("diffuseColor", ty.Color3f).Set(Gf.Vec3f(*map(float, diffuse)))
        sh.CreateInput("metallic", ty.Float).Set(float(metallic))
        sh.CreateInput("roughness", ty.Float).Set(float(roughness))
        if opacity < 0.999:
            sh.CreateInput("opacity", ty.Float).Set(float(opacity))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        return mat, sh

    def _make_uv_tex_mat(self, path: str, tex_file: Path, roughness: float = 0.58):
        from pxr import Gf, Sdf, UsdShade as S

        mat = S.Material.Define(self.stage, path)
        sh = S.Shader.Define(self.stage, mat.GetPath().AppendChild("shader"))
        sh.CreateIdAttr("UsdPreviewSurface")
        ty = Sdf.ValueTypeNames
        sh.CreateInput("metallic", ty.Float).Set(0.02)
        sh.CreateInput("roughness", ty.Float).Set(float(roughness))

        st_reader = S.Shader.Define(self.stage, mat.GetPath().AppendChild("stReader"))
        st_reader.CreateIdAttr("UsdPrimvarReader_float2")
        st_reader.CreateInput("varname", ty.Token).Set("st")

        tex = S.Shader.Define(self.stage, mat.GetPath().AppendChild("diffuseTex"))
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", ty.Asset).Set(Sdf.AssetPath(tex_file.resolve().as_posix()))
        tex.CreateInput("sourceColorSpace", ty.Token).Set("sRGB")
        tex.CreateInput("wrapS", ty.Token).Set("repeat")
        tex.CreateInput("wrapT", ty.Token).Set("repeat")
        tex.CreateInput("scale", ty.Float4).Set(Gf.Vec4f(1.0, 1.0, 1.0, 1.0))
        tex.CreateInput("st", ty.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")

        sh.CreateInput("diffuseColor", ty.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        return mat, sh, tex

    def _make_phys_mat(self, path: str, static_f: float, dynamic_f: float, restitution: float = 0.0):
        from pxr import UsdPhysics as P, UsdShade as S

        mat = S.Material.Define(self.stage, path)
        api = P.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr(float(static_f))
        api.CreateDynamicFrictionAttr(float(dynamic_f))
        api.CreateRestitutionAttr(float(restitution))
        return mat, api

    def _build_stage(self):
        import omni.usd
        from pxr import Gf, PhysxSchema as PX, Sdf, UsdGeom as Geo, UsdLux as L, UsdPhysics as P, UsdShade as S, Vt

        ctx = omni.usd.get_context()
        ctx.new_stage()
        self.stage = st = ctx.get_stage()
        Geo.SetStageMetersPerUnit(st, 1.0)
        Geo.SetStageUpAxis(st, Geo.Tokens.z)
        st.SetDefaultPrim(Geo.Xform.Define(st, "/World").GetPrim())

        # Physics scene (CPU MBP + TGS at 240 Hz)
        phys = P.Scene.Define(st, "/World/Physics")
        phys.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
        phys.CreateGravityMagnitudeAttr(9.81)
        px_scene = PX.PhysxSceneAPI.Apply(phys.GetPrim())
        px_scene.CreateEnableGPUDynamicsAttr(False)
        px_scene.CreateBroadphaseTypeAttr("MBP")
        px_scene.CreateTimeStepsPerSecondAttr(int(self.sim_cfg.physics_hz))
        px_scene.CreateSolverTypeAttr("TGS")
        px_scene.CreateEnableStabilizationAttr(True)

        # Dedicated Physics Materials (updated on reset for Friction DR)
        self.phys_table_mat, self.phys_table_api = self._make_phys_mat("/World/Looks/PhysTable", 0.75, 0.60, 0.0)
        self.phys_bracket_mat, self.phys_bracket_api = self._make_phys_mat("/World/Looks/PhysBracket", 1.15, 0.95, 0.0)
        self.phys_finger_mat, self.phys_finger_api = self._make_phys_mat("/World/Looks/PhysFinger", 1.60, 1.30, 0.0)

        self._build_workshop()
        self._build_lights()
        self._build_bracket()
        self._build_piper()
        self._build_cameras()

    def _build_workshop(self):
        from pxr import Gf, PhysxSchema as PX, Sdf, UsdGeom as Geo, UsdPhysics as P, UsdShade as S, Vt

        st = self.stage
        Geo.Xform.Define(st, "/World/Workshop")

        # 1. Static collision tabletop slab (surface at exact z = 0.0)
        tbl_col = Geo.Cube.Define(st, "/World/Workshop/TableCol")
        tbl_col.CreateSizeAttr(1.0)
        tbl_col.AddTranslateOp().Set(Gf.Vec3d(0.35, 0.0, -0.05))
        tbl_col.AddScaleOp().Set(Gf.Vec3f(2.20, 1.60, 0.10))
        tbl_col.GetVisibilityAttr().Set("invisible")
        p_col = tbl_col.GetPrim()
        P.CollisionAPI.Apply(p_col)
        pxc = PX.PhysxCollisionAPI.Apply(p_col)
        pxc.CreateContactOffsetAttr(0.0004)
        pxc.CreateRestOffsetAttr(0.0)
        S.MaterialBindingAPI.Apply(p_col).Bind(self.phys_table_mat, materialPurpose="physics")

        # 2. Visual UV-mapped tabletop quad (z = 0.0) + prebuilt 5 procedural texture PBR materials
        # Put warm oak wood grain FIRST as nominal (matches user's real workbench photos!)
        tex_dir = ASSETS_DIR / "textures"
        tex_files = sorted(
            tex_dir.glob("*.png"),
            key=lambda p: (0 if p.stem == "table_wood_light" else 1, p.name),
        )
        self.table_mats = []
        for idx, fp in enumerate(tex_files):
            mat, sh, tex = self._make_uv_tex_mat(f"/World/Looks/TableTex_{idx}", fp, roughness=0.58)
            self.table_mats.append((fp.stem, mat, sh, tex))
        if not self.table_mats:
            mat, sh = self._make_pbr_mat("/World/Looks/TableFallback", (0.72, 0.64, 0.50), 0.02, 0.62)
            self.table_mats.append(("fallback", mat, sh, None))

        tbl_vis = Geo.Mesh.Define(st, "/World/Workshop/TableTopVis")
        x0, x1 = -0.75, 1.45
        y0, y1 = -0.80, 0.80
        tbl_vis.CreatePointsAttr(
            Vt.Vec3fArray([Gf.Vec3f(x0, y0, 0.0), Gf.Vec3f(x1, y0, 0.0), Gf.Vec3f(x1, y1, 0.0), Gf.Vec3f(x0, y1, 0.0)])
        )
        tbl_vis.CreateFaceVertexCountsAttr(Vt.IntArray([4]))
        tbl_vis.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 3]))
        tbl_vis.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(0.0, 0.0, 1.0)] * 4))
        tbl_vis.SetNormalsInterpolation("vertex")
        tbl_vis.CreateSubdivisionSchemeAttr("none")
        st_pv = Geo.PrimvarsAPI(tbl_vis).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, Geo.Tokens.vertex)
        st_pv.Set(Vt.Vec2fArray([Gf.Vec2f(0.0, 0.0), Gf.Vec2f(3.0, 0.0), Gf.Vec2f(3.0, 2.2), Gf.Vec2f(0.0, 2.2)]))
        self.table_vis_prim = tbl_vis.GetPrim()
        S.MaterialBindingAPI.Apply(self.table_vis_prim).Bind(self.table_mats[0][1])

        # Tabletop solid wood/bench side thickness + aluminum extrusion frame + steel legs (visual only)
        mat_edge, _ = self._make_pbr_mat("/World/Looks/TableEdge", (0.38, 0.34, 0.30), 0.05, 0.65)
        mat_alum, _ = self._make_pbr_mat("/World/Looks/AlumFrame", (0.62, 0.66, 0.70), 0.80, 0.28)
        mat_steel, _ = self._make_pbr_mat("/World/Looks/SteelLeg", (0.28, 0.31, 0.35), 0.65, 0.35)
        mat_wall, _ = self._make_pbr_mat("/World/Looks/StudioWall", (0.58, 0.60, 0.62), 0.0, 0.85)
        mat_floor, _ = self._make_pbr_mat("/World/Looks/StudioFloor", (0.22, 0.24, 0.26), 0.12, 0.55)
        self.wall_mat_sh = st.GetPrimAtPath("/World/Looks/StudioWall/shader")

        def _vis_box(name: str, xyz, size, mat):
            c = Geo.Cube.Define(st, f"/World/Workshop/{name}")
            c.CreateSizeAttr(1.0)
            c.AddTranslateOp().Set(Gf.Vec3d(*map(float, xyz)))
            c.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
            S.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat)
            return c

        # Tabletop thickness underside (starts at z=-0.001 so top quad z=0 never z-fights)
        _vis_box("TableSlab", (0.35, 0.0, -0.022), (2.20, 1.60, 0.042), mat_edge)
        # Perimeter aluminum rails
        for sy in (-0.79, 0.79):
            _vis_box(f"RailY_{int(sy > 0)}", (0.35, sy, -0.058), (2.20, 0.032, 0.032), mat_alum)
        for sx in (-0.74, 1.44):
            _vis_box(f"RailX_{int(sx > 0)}", (sx, 0.0, -0.058), (0.032, 1.60, 0.032), mat_alum)
        for lx in (-0.68, 1.38):
            for ly in (-0.72, 0.72):
                _vis_box(f"Leg_{int(lx > 0)}_{int(ly > 0)}", (lx, ly, -0.43), (0.045, 0.045, 0.76), mat_steel)

        # Studio backdrop floor & walls (provides natural RTX bounce lighting & clean overview backdrop)
        _vis_box("StudioFloor", (0.35, 0.0, -0.82), (8.0, 8.0, 0.04), mat_floor)
        _vis_box("WallBack", (1.65, 0.0, 0.60), (0.05, 6.0, 3.0), mat_wall)
        _vis_box("WallLeft", (0.35, 1.65, 0.60), (6.0, 0.05, 3.0), mat_wall)
        _vis_box("WallRight", (0.35, -1.65, 0.60), (6.0, 0.05, 3.0), mat_wall)

        # 3. Target Placement Mat (visual-only, zero collision!) + crisp border strips
        px, py = self.sim_cfg.place_center
        hx, hy = self.sim_cfg.place_zone_half_extent
        self.place_mat, self.place_mat_sh = self._make_pbr_mat(
            "/World/Looks/PlaceMat", (0.14, 0.42, 0.24), 0.02, 0.62
        )
        border_mat, _ = self._make_pbr_mat("/World/Looks/PlaceBorder", (0.82, 0.88, 0.84), 0.02, 0.50)
        _vis_box("PlaceMat", (px, py, 0.0004), (2.0 * hx, 2.0 * hy, 0.0008), self.place_mat)
        bw = 0.004
        _vis_box("PlaceBorderN", (px, py + hy - bw * 0.5, 0.0009), (2.0 * hx, bw, 0.0004), border_mat)
        _vis_box("PlaceBorderS", (px, py - hy + bw * 0.5, 0.0009), (2.0 * hx, bw, 0.0004), border_mat)
        _vis_box("PlaceBorderE", (px + hx - bw * 0.5, py, 0.0009), (bw, 2.0 * hy, 0.0004), border_mat)
        _vis_box("PlaceBorderW", (px - hx + bw * 0.5, py, 0.0009), (bw, 2.0 * hy, 0.0004), border_mat)

        # 4. Pre-spawned background visual distractors (teleported below table when inactive; zero collision!)
        self.distractors = []
        for idx in range(3):
            d_mat, d_sh = self._make_pbr_mat(f"/World/Looks/Distractor_{idx}", (0.5, 0.5, 0.5), 0.10, 0.50)
            if idx < 2:
                prim = Geo.Cube.Define(st, f"/World/Workshop/Distractor{idx}")
                prim.CreateSizeAttr(1.0)
            else:
                prim = Geo.Cylinder.Define(st, f"/World/Workshop/Distractor{idx}")
                prim.CreateRadiusAttr(0.5)
                prim.CreateHeightAttr(1.0)
            t_op = prim.AddTranslateOp()
            r_op = prim.AddOrientOp()
            s_op = prim.AddScaleOp()
            t_op.Set(Gf.Vec3d(0.0, 0.0, -5.0))
            r_op.Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            s_op.Set(Gf.Vec3f(0.03, 0.03, 0.03))
            S.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(d_mat)
            self.distractors.append((t_op, r_op, s_op, d_sh))

    def _build_lights(self):
        from pxr import Gf, UsdGeom as Geo, UsdLux as L

        st = self.stage
        Geo.Xform.Define(st, "/World/Lights")

        self.dome_light = L.DomeLight.Define(st, "/World/Lights/Fill")
        self.dome_light.CreateIntensityAttr(540.0)
        self.dome_light.CreateColorAttr(Gf.Vec3f(0.94, 0.96, 1.0))

        # 3 studio RectLight softboxes aimed at tabletop center [0.40, 0.0, 0.04]
        self.softbox_specs = [
            (np.array([-0.35, -0.55, 1.35]), 1.15, 0.50, 2700.0, np.array([1.0, 0.96, 0.90])),
            (np.array([0.75, 0.58, 1.42]), 1.05, 0.55, 2300.0, np.array([0.88, 0.94, 1.0])),
            (np.array([1.05, -0.55, 0.82]), 0.45, 0.75, 1100.0, np.array([0.94, 0.96, 1.0])),
        ]
        self.softboxes = []
        aim = np.array([0.40, 0.0, 0.04])
        for i, (pos, w, h, intensity, col) in enumerate(self.softbox_specs):
            rl = L.RectLight.Define(st, f"/World/Lights/Softbox{i}")
            rl.CreateIntensityAttr(float(intensity))
            rl.CreateWidthAttr(float(w))
            rl.CreateHeightAttr(float(h))
            rl.CreateColorAttr(Gf.Vec3f(*map(float, col)))
            ops = _add_xform_ops(rl, _cam_view_matrix(pos, aim))
            self.softboxes.append((rl, ops))

    def _build_bracket(self):
        from pxr import Gf, PhysxSchema as PX, UsdGeom as Geo, UsdPhysics as P, UsdShade as S

        st = self.stage
        b_xform = Geo.Xform.Define(st, "/World/Bracket")
        self.bracket_ops = _add_xform_ops(b_xform, _frame((0.42, -0.17, 0.02)))

        prim = b_xform.GetPrim()
        P.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(False)
        mass_api = P.MassAPI.Apply(prim)
        mass_api.CreateMassAttr(float(self.base_mass))
        mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, self.com_local)))
        mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, self.inertia_diag)))
        mass_api.CreatePrincipalAxesAttr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

        px_rb = PX.PhysxRigidBodyAPI.Apply(prim)
        px_rb.CreateSolverPositionIterationCountAttr(32)
        px_rb.CreateSolverVelocityIterationCountAttr(2)
        px_rb.CreateSleepThresholdAttr(0.0)
        px_rb.CreateLinearDampingAttr(0.08)
        px_rb.CreateAngularDampingAttr(0.15)
        px_rb.CreateMaxDepenetrationVelocityAttr(0.4)
        PX.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)

        # 1. Load ALL 8 full-CAD visual submeshes from bracket.npz with authentic PBR shaders
        self.bracket_pbr_shaders = []
        Geo.Xform.Define(st, "/World/Bracket/Vis")
        with np.load(SRC_BRACKET_NPZ, allow_pickle=True) as bdata:
            for mat_key in bdata.files:
                safe_name, diff, met, rough = BRACKET_PBR_SPEC[mat_key]
                mat, sh = self._make_pbr_mat(f"/World/Looks/Bracket_{safe_name}", diff, met, rough)
                self.bracket_pbr_shaders.append((mat_key, sh, np.array(diff, dtype=np.float64), rough))
                m_prim = Geo.Mesh.Define(st, f"/World/Bracket/Vis/{safe_name}")
                _populate_tri_mesh(m_prim, bdata[mat_key])
                S.MaterialBindingAPI.Apply(m_prim.GetPrim()).Bind(mat)

        # 2. Load exact 228 analytical collision boxes from bracket_colored.urdf
        Geo.Xform.Define(st, "/World/Bracket/Col")
        urdf_root = ET.parse(BRACKET_URDF).getroot()
        cols = urdf_root.findall("./link/collision")
        for idx, col in enumerate(cols):
            xyz = np.fromstring(col.find("origin").get("xyz"), sep=" ", dtype=np.float64)
            sz = np.fromstring(col.find("geometry/box").get("size"), sep=" ", dtype=np.float64)
            c = Geo.Cube.Define(st, f"/World/Bracket/Col/b{idx:03d}")
            c.CreateSizeAttr(1.0)
            c.AddTranslateOp().Set(Gf.Vec3d(*map(float, xyz)))
            c.AddScaleOp().Set(Gf.Vec3f(*map(float, sz)))
            c.GetVisibilityAttr().Set("invisible")
            cp = c.GetPrim()
            P.CollisionAPI.Apply(cp)
            pxc = PX.PhysxCollisionAPI.Apply(cp)
            pxc.CreateContactOffsetAttr(0.0003)
            pxc.CreateRestOffsetAttr(0.0)
            S.MaterialBindingAPI.Apply(cp).Bind(self.phys_bracket_mat, materialPurpose="physics")

    def _build_piper(self):
        from pxr import Gf, PhysxSchema as PX, Sdf, UsdGeom as Geo, UsdPhysics as P, UsdShade as S

        st = self.stage
        root_path = "/World/PiPER"
        root_xf = Geo.Xform.Define(st, root_path)
        root_prim = root_xf.GetPrim()
        P.ArticulationRootAPI.Apply(root_prim)
        art_api = PX.PhysxArticulationAPI.Apply(root_prim)
        art_api.CreateEnabledSelfCollisionsAttr(False)
        art_api.CreateSolverPositionIterationCountAttr(32)
        art_api.CreateSolverVelocityIterationCountAttr(2)

        # Authentic AgileX PiPER PBR materials
        mat_dark, _ = self._make_pbr_mat("/World/Looks/PiperDark", (0.045, 0.055, 0.070), 0.58, 0.34)
        mat_body, _ = self._make_pbr_mat("/World/Looks/PiperBody", (0.68, 0.72, 0.76), 0.32, 0.26)
        mat_grip, _ = self._make_pbr_mat("/World/Looks/PiperGrip", (0.032, 0.038, 0.046), 0.25, 0.42)
        mat_aqua, _ = self._make_pbr_mat("/World/Looks/PiperAqua", (0.012, 0.44, 0.48), 0.35, 0.22)
        mat_pad, _ = self._make_pbr_mat("/World/Looks/PiperRubberPad", (0.025, 0.028, 0.032), 0.02, 0.72)

        def _apply_rigid(prim, mass: float, com, inertia_3x3: np.ndarray, contact_report: bool = True):
            if contact_report:
                PX.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
            P.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(False)
            m_api = P.MassAPI.Apply(prim)
            m_api.CreateMassAttr(float(mass))
            m_api.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com)))
            eig, U = np.linalg.eigh(inertia_3x3)
            if np.linalg.det(U) < 0:
                U[:, 2] *= -1.0
            m_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*np.maximum(eig, 1e-6).tolist()))
            m_api.CreatePrincipalAxesAttr(_mat_to_quatf(U))
            PX.PhysxRigidBodyAPI.Apply(prim).CreateMaxDepenetrationVelocityAttr(0.4)

        def _set_joint_frames(j, parent_path: Optional[str], child_path: str, T0: np.ndarray, T1: Optional[np.ndarray] = None):
            if parent_path:
                j.CreateBody0Rel().SetTargets([Sdf.Path(parent_path)])
            j.CreateBody1Rel().SetTargets([Sdf.Path(child_path)])
            j.CreateLocalPos0Attr(Gf.Vec3f(*map(float, T0[:3, 3])))
            j.CreateLocalRot0Attr(_mat_to_quatf(T0[:3, :3]))
            if T1 is None:
                j.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
                j.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            else:
                j.CreateLocalPos1Attr(Gf.Vec3f(*map(float, T1[:3, 3])))
                j.CreateLocalRot1Attr(_mat_to_quatf(T1[:3, :3]))
            j.CreateCollisionEnabledAttr(False)

        def _set_drive(j, typ: str, lo: float, hi: float, stiffness: float, damping: float, max_force: float, target: float):
            j.CreateLowerLimitAttr(float(lo))
            j.CreateUpperLimitAttr(float(hi))
            st_api = PX.JointStateAPI.Apply(j.GetPrim(), typ)
            st_api.CreatePositionAttr(float(target))
            st_api.CreateVelocityAttr(0.0)
            d_api = P.DriveAPI.Apply(j.GetPrim(), typ)
            d_api.CreateTypeAttr("force")
            d_api.CreateTargetPositionAttr(float(target))
            d_api.CreateStiffnessAttr(float(stiffness))
            d_api.CreateDampingAttr(float(damping))
            d_api.CreateMaxForceAttr(float(max_force))

        urdf = ET.parse(SRC_PIPER_URDF).getroot()
        q0 = np.array(self.sim_cfg.q_home, dtype=np.float64)
        Ts0 = self.ik.fk_all(q0)

        nom_stiff = [650.0, 950.0, 720.0, 260.0, 260.0, 140.0]
        nom_damp = [18.0, 28.0, 22.0, 8.0, 7.5, 4.0]

        with np.load(SRC_PIPER_VISUAL_NPZ, allow_pickle=True) as vis:
            # Build link0..link6 (link6 includes fixed gripper_base mesh & combined inertia)
            for j in range(7):
                lpath = f"{root_path}/link{j}"
                lxf = Geo.Xform.Define(st, lpath)
                _add_xform_ops(lxf, Ts0[j])
                lprim = lxf.GetPrim()

                uname = f"link{j}" if j > 0 else "base_link"
                u_in = urdf.find(f"./link[@name='{uname}']/inertial")
                mass = float(u_in.find("mass").get("value"))
                com = np.fromstring(u_in.find("origin").get("xyz"), sep=" ", dtype=np.float64)
                A = u_in.find("inertia")
                I_mat = np.array(
                    [[float(A.get("i" + "".join(sorted([a, b])))) for a in "xyz"] for b in "xyz"],
                    dtype=np.float64,
                )
                if j == 6:
                    # Merge fixed gripper_base into link6 (avoids tiny 7g body mass ratio in TGS)
                    mass = 0.457
                    com = np.array([0.0, 0.0, 0.032], dtype=np.float64)
                    I_mat = np.diag([0.00094, 0.00072, 0.00040])
                _apply_rigid(lprim, mass, com, I_mat, contact_report=(j > 0))

                # Visual mesh
                vm = Geo.Mesh.Define(st, f"{lpath}/vis")
                _populate_tri_mesh(vm, vis[uname])
                lmat = mat_dark if j in (0, 1, 4, 6) else mat_body
                S.MaterialBindingAPI.Apply(vm.GetPrim()).Bind(lmat)

                # Subtle cyan joint accent ring on links 1, 2, 3, 5
                if j in (1, 2, 3, 5):
                    r_ring = {1: 0.034, 2: 0.031, 3: 0.029, 5: 0.022}[j]
                    ring = Geo.Cylinder.Define(st, f"{lpath}/ring")
                    ring.CreateRadiusAttr(r_ring)
                    ring.CreateHeightAttr(0.015)
                    S.MaterialBindingAPI.Apply(ring.GetPrim()).Bind(mat_aqua)

                # Arm link collision proxies (convexHull on link1..link5; exact box on gripper_base)
                if 1 <= j <= 5:
                    P.CollisionAPI.Apply(vm.GetPrim())
                    P.MeshCollisionAPI.Apply(vm.GetPrim()).CreateApproximationAttr("convexHull")
                    pxc = PX.PhysxCollisionAPI.Apply(vm.GetPrim())
                    pxc.CreateContactOffsetAttr(0.0005)
                    pxc.CreateRestOffsetAttr(0.0)
                elif j == 6:
                    # Visual gripper_base mesh
                    gm = Geo.Mesh.Define(st, f"{lpath}/gripper_base_vis")
                    _populate_tri_mesh(gm, vis["gripper_base"])
                    S.MaterialBindingAPI.Apply(gm.GetPrim()).Bind(mat_grip)
                    # Accurate collision box for gripper_base (for table collision safety checks)
                    gb_col = Geo.Cube.Define(st, f"{lpath}/gripper_base_col")
                    gb_col.CreateSizeAttr(1.0)
                    gb_col.AddTranslateOp().Set(Gf.Vec3d(-0.005, 0.0, 0.031))
                    gb_col.AddScaleOp().Set(Gf.Vec3f(0.068, 0.136, 0.058))
                    gb_col.GetVisibilityAttr().Set("invisible")
                    gp = gb_col.GetPrim()
                    P.CollisionAPI.Apply(gp)
                    pxc = PX.PhysxCollisionAPI.Apply(gp)
                    pxc.CreateContactOffsetAttr(0.0004)
                    pxc.CreateRestOffsetAttr(0.0)

                if j == 0:
                    fix = P.FixedJoint.Define(st, f"{root_path}/base_mount")
                    _set_joint_frames(fix, None, lpath, _frame())
                else:
                    rev = P.RevoluteJoint.Define(st, f"{root_path}/joint{j}")
                    _set_joint_frames(rev, f"{root_path}/link{j - 1}", lpath, self.ik.T_orig[j - 1])
                    rev.CreateAxisAttr("Z")
                    _set_drive(
                        rev,
                        "angular",
                        math.degrees(float(self.arm_ll[j - 1])),
                        math.degrees(float(self.arm_ul[j - 1])),
                        nom_stiff[j - 1],
                        nom_damp[j - 1],
                        float(self.sim_cfg.nominal_arm_force),
                        math.degrees(float(q0[j - 1])),
                    )

            # Build parallel gripper fingers link7 (q7 in [0, 0.035]) and link8 (q8 in [-0.035, 0])
            T_l6 = Ts0[6]
            T_j7_orig = _frame((0.0, 0.0, 0.1358), _rx(math.pi * 0.5))
            # joint8 URDF origin: xyz=(0,0,0.1358), rpy=(pi/2, 0, -pi), axis=(0,0,-1)
            # Flip both local0 & local1 by Rx(pi) so USD axis='Z' matches URDF axis=(0,0,-1) identically!
            T_j8_orig = _frame((0.0, 0.0, 0.1358), _rz(-math.pi) @ _rx(math.pi * 0.5))
            T_flip_z = _frame((0.0, 0.0, 0.0), _rx(math.pi))
            open_h = float(self.sim_cfg.open_half)

            finger_specs = [
                ("link7", "joint7", T_j7_orig, None, 0.0, 0.035, open_h),
                ("link8", "joint8", T_j8_orig @ T_flip_z, T_flip_z, -0.035, 0.0, -open_h),
            ]
            for lname, jname, T0_j, T1_j, lo_f, hi_f, init_q in finger_specs:
                fpath = f"{root_path}/{lname}"
                # Compute exact initial world pose of finger link at init_q
                T_slide = _frame((0.0, 0.0, init_q))
                if T1_j is None:
                    T_finger = T_l6 @ T0_j @ T_slide
                else:
                    T_finger = T_l6 @ T0_j @ T_slide @ np.linalg.inv(T1_j)

                fxf = Geo.Xform.Define(st, fpath)
                _add_xform_ops(fxf, T_finger)
                fprim = fxf.GetPrim()
                # Slightly boosted finger mass (0.055 kg) for rock-solid PhysX TGS mass-ratio clamping
                _apply_rigid(
                    fprim,
                    mass=0.055,
                    com=[0.0, -0.038, 0.010],
                    inertia_3x3=np.diag([8.0e-5, 2.0e-5, 8.0e-5]),
                    contact_report=True,
                )

                # Native STL visual mesh
                fvis = Geo.Mesh.Define(st, f"{fpath}/vis")
                _populate_tri_mesh(fvis, vis[lname])
                S.MaterialBindingAPI.Apply(fvis.GetPrim()).Bind(mat_grip)

                # Subtle dark rubber pad visual strip on inner clamping face (authenticity!)
                pad_vis = Geo.Cube.Define(st, f"{fpath}/pad_vis")
                pad_vis.CreateSizeAttr(1.0)
                pad_vis.AddTranslateOp().Set(Gf.Vec3d(0.0, -0.008, 0.0012))
                pad_vis.AddScaleOp().Set(Gf.Vec3f(0.023, 0.0155, 0.0020))
                S.MaterialBindingAPI.Apply(pad_vis.GetPrim()).Bind(mat_pad)

                # Exact fingertip clamping pad collision box:
                # Z_link6 in [0.1198, 0.1358] (y_local in [-0.016, 0.0]), width 24 mm, thickness 8 mm,
                # flat inner face at z_local = 0.0 (Y_link6 = 0 when closed!).
                for cname, c_xyz, c_sz in (
                    ("tip_pad_col", (0.0, -0.008, 0.004), (0.024, 0.016, 0.008)),
                    ("upper_shaft_col", (0.0, -0.042, 0.010), (0.030, 0.052, 0.015)),
                ):
                    cb = Geo.Cube.Define(st, f"{fpath}/{cname}")
                    cb.CreateSizeAttr(1.0)
                    cb.AddTranslateOp().Set(Gf.Vec3d(*c_xyz))
                    cb.AddScaleOp().Set(Gf.Vec3f(*c_sz))
                    cb.GetVisibilityAttr().Set("invisible")
                    cp = cb.GetPrim()
                    P.CollisionAPI.Apply(cp)
                    pxc = PX.PhysxCollisionAPI.Apply(cp)
                    pxc.CreateContactOffsetAttr(0.0003)
                    pxc.CreateRestOffsetAttr(0.0)
                    S.MaterialBindingAPI.Apply(cp).Bind(self.phys_finger_mat, materialPurpose="physics")

                pris = P.PrismaticJoint.Define(st, f"{root_path}/{jname}")
                _set_joint_frames(pris, f"{root_path}/link6", fpath, T0_j, T1_j)
                pris.CreateAxisAttr("Z")
                _set_drive(
                    pris,
                    "linear",
                    lo_f,
                    hi_f,
                    12000.0,
                    140.0,
                    35.0,
                    init_q,
                )

    def _set_camera_fov(self, cam_prim, vfov_deg: float, aspect: float = 1.0):
        # Horizontal aperture = 36 mm -> vertical aperture = 36 / aspect
        h_ap = 36.0
        v_ap = h_ap / float(aspect)
        focal = (0.5 * v_ap) / math.tan(math.radians(float(vfov_deg)) * 0.5)
        cam_prim.CreateHorizontalApertureAttr(h_ap)
        cam_prim.CreateVerticalApertureAttr(v_ap)
        cam_prim.CreateFocalLengthAttr(float(focal))

    def _build_cameras(self):
        from pxr import Gf, UsdGeom as Geo

        st = self.stage

        # 1. Overhead workspace camera (192x192 square)
        self.ov_cam_prim = Geo.Camera.Define(st, "/World/CamOverhead")
        self.ov_cam_prim.CreateClippingRangeAttr(Gf.Vec2f(0.03, 10.0))
        self._set_camera_fov(self.ov_cam_prim, self.sim_cfg.overhead_fov, aspect=1.0)
        self.ov_cam_ops = _add_xform_ops(
            self.ov_cam_prim,
            _cam_view_matrix(self.sim_cfg.overhead_eye, self.sim_cfg.overhead_target, self.sim_cfg.overhead_up),
        )

        # 2. Wrist eye-in-hand camera attached to /World/PiPER/link6 (192x192 square)
        self.wr_cam_prim = Geo.Camera.Define(st, "/World/PiPER/link6/CamWrist")
        self.wr_cam_prim.CreateClippingRangeAttr(Gf.Vec2f(0.015, 10.0))
        self._set_camera_fov(self.wr_cam_prim, self.sim_cfg.wrist_fov, aspect=1.0)
        self.wr_cam_ops = _add_xform_ops(
            self.wr_cam_prim,
            _cam_view_matrix(self.sim_cfg.wrist_local_eye, self.sim_cfg.wrist_local_target, self.sim_cfg.wrist_local_up),
        )

        # 3. 3D Overview camera (prim is free; RenderProduct only created when enable_overview=True!)
        self.overview_cam_prim = Geo.Camera.Define(st, "/World/CamOverview")
        self.overview_cam_prim.CreateClippingRangeAttr(Gf.Vec2f(0.03, 15.0))
        self._set_camera_fov(self.overview_cam_prim, 48.0, aspect=480.0 / 360.0)
        _add_xform_ops(
            self.overview_cam_prim,
            _cam_view_matrix((1.05, -0.76, 0.64), (0.28, 0.0, 0.14), (0.0, 0.0, 1.0)),
        )

    # ------------------------------------------------------------------
    # Contact Reports & Fabric Sync
    # ------------------------------------------------------------------
    def _on_contact_report(self, headers, data):
        from pxr import PhysicsSchemaTools as Tools

        for h in headers:
            n = int(h.num_contact_data)
            if n <= 0:
                continue
            p0 = str(Tools.intToSdfPath(h.actor0))
            p1 = str(Tools.intToSdfPath(h.actor1))
            pair = (p0, p1) if p0 <= p1 else (p1, p0)
            off = int(h.contact_data_offset)
            total_imp = 0.0
            for k in range(off, off + n):
                imp = data[k].impulse
                total_imp += math.sqrt(float(imp[0]) ** 2 + float(imp[1]) ** 2 + float(imp[2]) ** 2)
            force_n = total_imp / self.dt
            prev = self._substep_contacts.get(pair, 0.0)
            if force_n > prev:
                self._substep_contacts[pair] = force_n

    def _sync_and_render(self, ticks: Optional[int] = None):
        self.phys.update_transformations(True, True, True)
        try:
            import omni.physxfabric

            omni.physxfabric.get_physx_fabric_interface().force_update(self.dt, self.sim_time)
        except ImportError:
            pass
        n_ticks = self.render_ticks if ticks is None else int(ticks)
        for _ in range(n_ticks):
            self.app.update()

    # ------------------------------------------------------------------
    # Domain Randomization (In-Place Stage Reuse — Zero Prim Creation!)
    # ------------------------------------------------------------------
    def _apply_domain_randomization(self, dr_strength: float):
        from pxr import Gf, UsdShade as S

        s = float(dr_strength) if self.dr_cfg.enabled else 0.0
        dr = self.dr_cfg

        # 1. Tabletop PBR texture & tint + target placement mat tint
        if s > 0.0:
            idx = int(self.rng.integers(0, len(self.table_mats)))
            _, t_mat, t_sh, t_tex = self.table_mats[idx]
            S.MaterialBindingAPI(self.table_vis_prim).Bind(t_mat)
            if t_tex is not None:
                tint = np.clip(1.0 + self.rng.uniform(-0.18 * s, 0.14 * s, size=3), 0.55, 1.15)
                t_tex.GetInput("scale").Set(Gf.Vec4f(float(tint[0]), float(tint[1]), float(tint[2]), 1.0))
            t_sh.GetInput("roughness").Set(float(np.clip(0.58 + self.rng.uniform(-0.16 * s, 0.18 * s), 0.35, 0.85)))

            pad_col = np.clip(
                np.array([0.14, 0.42, 0.24]) + self.rng.uniform(-0.06 * s, 0.06 * s, size=3), 0.06, 0.70
            )
            self.place_mat_sh.GetInput("diffuseColor").Set(Gf.Vec3f(*map(float, pad_col)))
        else:
            _, t_mat, t_sh, t_tex = self.table_mats[0]
            S.MaterialBindingAPI(self.table_vis_prim).Bind(t_mat)
            if t_tex is not None:
                t_tex.GetInput("scale").Set(Gf.Vec4f(1.0, 1.0, 1.0, 1.0))
            t_sh.GetInput("roughness").Set(0.58)
            self.place_mat_sh.GetInput("diffuseColor").Set(Gf.Vec3f(0.14, 0.42, 0.24))

        # 2. Bracket subtle PBR albedo & roughness jitter
        # Use multiplicative brightness + mild neutral chroma jitter so dark charcoal stays authentic charcoal (never purple!)
        for _, b_sh, base_diff, base_r in self.bracket_pbr_shaders:
            if s > 0.0:
                lum_scale = float(np.clip(1.0 + self.rng.uniform(-0.22 * s, 0.24 * s), 0.65, 1.35))
                chroma = 1.0 + self.rng.uniform(-0.07 * s, 0.07 * s, size=3)
                c = np.clip(base_diff * lum_scale * chroma, 0.015, 0.95)
                r = float(np.clip(base_r + self.rng.uniform(-0.08 * s, 0.08 * s), 0.14, 0.90))
            else:
                c, r = base_diff, base_r
            b_sh.GetInput("diffuseColor").Set(Gf.Vec3f(*map(float, c)))
            b_sh.GetInput("roughness").Set(float(r))

        # 3. Lighting DR (DomeLight + 3 RectLight softboxes)
        aim = np.array([0.40, 0.0, 0.04])
        if s > 0.0:
            dome_scale = float(np.clip(1.0 + self.rng.uniform(-0.30 * s, 0.30 * s), 0.55, 1.45))
            c_jit = dr.light_color_jitter * s
            dome_col = np.clip(np.array([0.92, 0.95, 1.0]) + self.rng.uniform(-c_jit, c_jit, size=3), 0.70, 1.15)
            self.dome_light.GetIntensityAttr().Set(float(480.0 * dome_scale))
            self.dome_light.GetColorAttr().Set(Gf.Vec3f(*map(float, dome_col)))
            for (rl, ops), (b_pos, _, _, b_int, b_col) in zip(self.softboxes, self.softbox_specs):
                p_j = b_pos + self.rng.uniform([-0.28 * s, -0.28 * s, -0.15 * s], [0.28 * s, 0.28 * s, 0.18 * s])
                p_j[2] = max(0.65, float(p_j[2]))
                _set_xform_ops(ops, _cam_view_matrix(p_j, aim))
                i_scale = float(np.clip(1.0 + self.rng.uniform(-0.35 * s, 0.35 * s), 0.45, 1.55))
                col_j = np.clip(b_col + self.rng.uniform(-c_jit, c_jit, size=3), 0.65, 1.15)
                rl.GetIntensityAttr().Set(float(b_int * i_scale))
                rl.GetColorAttr().Set(Gf.Vec3f(*map(float, col_j)))
        else:
            self.dome_light.GetIntensityAttr().Set(480.0)
            self.dome_light.GetColorAttr().Set(Gf.Vec3f(0.92, 0.95, 1.0))
            for (rl, ops), (b_pos, _, _, b_int, b_col) in zip(self.softboxes, self.softbox_specs):
                _set_xform_ops(ops, _cam_view_matrix(b_pos, aim))
                rl.GetIntensityAttr().Set(float(b_int))
                rl.GetColorAttr().Set(Gf.Vec3f(*map(float, b_col)))

        # 4. Camera Extrinsics & FOV DR
        self.ep_ov_eye = np.array(self.sim_cfg.overhead_eye, dtype=np.float64)
        self.ep_ov_tgt = np.array(self.sim_cfg.overhead_target, dtype=np.float64)
        self.ep_ov_fov = float(self.sim_cfg.overhead_fov)
        self.ep_wr_eye = np.array(self.sim_cfg.wrist_local_eye, dtype=np.float64)
        self.ep_wr_tgt = np.array(self.sim_cfg.wrist_local_target, dtype=np.float64)
        self.ep_wr_fov = float(self.sim_cfg.wrist_fov)
        if s > 0.0:
            self.ep_ov_eye += self.rng.uniform(-dr.cam_overhead_pos_jitter * s, dr.cam_overhead_pos_jitter * s, size=3)
            self.ep_ov_tgt[:2] += self.rng.uniform(
                -dr.cam_overhead_target_jitter * s, dr.cam_overhead_target_jitter * s, size=2
            )
            self.ep_ov_fov += float(self.rng.uniform(-dr.cam_overhead_fov_jitter * s, dr.cam_overhead_fov_jitter * s))
            self.ep_wr_eye += self.rng.uniform(-dr.cam_wrist_pos_jitter * s, dr.cam_wrist_pos_jitter * s, size=3)
            self.ep_wr_tgt += self.rng.uniform(-dr.cam_wrist_target_jitter * s, dr.cam_wrist_target_jitter * s, size=3)
            self.ep_wr_fov += float(self.rng.uniform(-2.0 * s, 2.0 * s))

        _set_xform_ops(
            self.ov_cam_ops, _cam_view_matrix(self.ep_ov_eye, self.ep_ov_tgt, self.sim_cfg.overhead_up)
        )
        self._set_camera_fov(self.ov_cam_prim, self.ep_ov_fov, aspect=1.0)
        _set_xform_ops(
            self.wr_cam_ops, _cam_view_matrix(self.ep_wr_eye, self.ep_wr_tgt, self.sim_cfg.wrist_local_up)
        )
        self._set_camera_fov(self.wr_cam_prim, self.ep_wr_fov, aspect=1.0)

        # 5. Pre-spawned background visual distractors (teleport out of sight when inactive)
        n_active = 0
        if s > 0.0 and self.rng.random() < min(0.85, dr.distractor_prob * s):
            n_active = int(self.rng.integers(1, len(self.distractors) + 1))
        for idx, (t_op, r_op, s_op, d_sh) in enumerate(self.distractors):
            if idx < n_active:
                zone = int(self.rng.integers(0, 3))
                if zone == 0:
                    dx, dy = float(self.rng.uniform(0.64, 0.78)), float(self.rng.uniform(-0.34, 0.34))
                elif zone == 1:
                    dx, dy = float(self.rng.uniform(0.25, 0.60)), float(self.rng.uniform(-0.44, -0.35))
                else:
                    dx, dy = float(self.rng.uniform(0.25, 0.60)), float(self.rng.uniform(0.35, 0.44))
                sz = self.rng.uniform([0.025, 0.025, 0.015], [0.075, 0.075, 0.055])
                yaw_d = float(self.rng.uniform(-math.pi, math.pi))
                t_op.Set(Gf.Vec3d(dx, dy, float(sz[2]) * 0.5))
                r_op.Set(_mat_to_quatf(_rz(yaw_d)))
                s_op.Set(Gf.Vec3f(*map(float, sz)))
                col_d = self.rng.uniform(0.10, 0.85, size=3)
                d_sh.GetInput("diffuseColor").Set(Gf.Vec3f(*map(float, col_d)))
                d_sh.GetInput("roughness").Set(float(self.rng.uniform(0.25, 0.80)))
            else:
                t_op.Set(Gf.Vec3d(0.0, 0.0, -5.0))

        # 6. Physical DR (mass, friction, grip force, arm gains, proprio bias)
        if s > 0.0:
            def _interp(rng_pair):
                lo, hi = rng_pair
                mid = 0.5 * (lo + hi)
                half = 0.5 * (hi - lo) * s
                return float(self.rng.uniform(max(0.20, mid - half), mid + half))

            f_finger = max(1.15, _interp(dr.finger_friction_range))
            f_table = _interp(dr.table_friction_range)
            f_bracket = _interp(dr.bracket_friction_range)
            mass_scale = _interp(dr.mass_scale_range)
            self.ep_grip_force = float(self._nom_grip_force * _interp(dr.grip_force_scale_range))
            kp_scale = _interp(dr.arm_kp_scale_range)
            self.ep_q_bias = self.rng.uniform(-dr.proprio_q_bias_range * s, dr.proprio_q_bias_range * s, size=6)
        else:
            f_finger, f_table, f_bracket, mass_scale = 1.60, 0.75, 1.15, 1.0
            self.ep_grip_force = float(self._nom_grip_force)
            kp_scale = 1.0
            self.ep_q_bias = np.zeros(6, dtype=np.float64)

        # Update physics material frictions on USD (and via PhysX API)
        self.phys_table_api.GetStaticFrictionAttr().Set(float(f_table))
        self.phys_table_api.GetDynamicFrictionAttr().Set(float(f_table * 0.82))
        self.phys_bracket_api.GetStaticFrictionAttr().Set(float(f_bracket))
        self.phys_bracket_api.GetDynamicFrictionAttr().Set(float(f_bracket * 0.85))
        self.phys_finger_api.GetStaticFrictionAttr().Set(float(f_finger))
        self.phys_finger_api.GetDynamicFrictionAttr().Set(float(f_finger * 0.82))

        # Live PhysX tensor updates for bracket mass & PiPER drive stiffness/damping/maxForce
        try:
            self.bracket_view.set_masses(np.array([self.base_mass * mass_scale], dtype=np.float32), self._idx0)
        except Exception:
            pass

        stiff_all = np.zeros((1, self.n_dofs), dtype=np.float32)
        damp_all = np.zeros((1, self.n_dofs), dtype=np.float32)
        force_all = np.zeros((1, self.n_dofs), dtype=np.float32)
        stiff_all[0, self.arm_dof_ids] = self._nom_arm_stiffness * float(kp_scale)
        damp_all[0, self.arm_dof_ids] = self._nom_arm_damping * float(math.sqrt(kp_scale))
        force_all[0, self.arm_dof_ids] = self._nom_arm_max_force
        stiff_all[0, self.j7_dof_id] = self._nom_grip_stiffness
        stiff_all[0, self.j8_dof_id] = self._nom_grip_stiffness
        damp_all[0, self.j7_dof_id] = self._nom_grip_damping
        damp_all[0, self.j8_dof_id] = self._nom_grip_damping
        force_all[0, self.j7_dof_id] = self.ep_grip_force
        force_all[0, self.j8_dof_id] = self.ep_grip_force
        try:
            self.arm_view.set_dof_stiffnesses(stiff_all, self._idx0)
            self.arm_view.set_dof_dampings(damp_all, self._idx0)
            self.arm_view.set_dof_max_forces(force_all, self._idx0)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Low-Level PhysX Substepping & Actuation
    # ------------------------------------------------------------------
    def _send_targets(self, q6: np.ndarray, grip_half: float, vel6: Optional[np.ndarray] = None, grip_vel: float = 0.0):
        tgt = np.zeros((1, self.n_dofs), dtype=np.float32)
        vel = np.zeros((1, self.n_dofs), dtype=np.float32)
        tgt[0, self.arm_dof_ids] = q6.astype(np.float32)
        tgt[0, self.j7_dof_id] = float(grip_half)
        tgt[0, self.j8_dof_id] = float(-grip_half)
        if vel6 is not None:
            vel[0, self.arm_dof_ids] = vel6.astype(np.float32)
        vel[0, self.j7_dof_id] = float(grip_vel)
        vel[0, self.j8_dof_id] = float(-grip_vel)
        self.arm_view.set_dof_position_targets(tgt, self._idx0)
        self.arm_view.set_dof_velocity_targets(vel, self._idx0)

    def _phys_step_once(self):
        self.engine.simulate(self.dt, self.sim_time)
        self.engine.fetch_results()
        self.sim_time += self.dt

    # ------------------------------------------------------------------
    # Gym-Style Reset & Step API (Exact Contract Match to tabletop_env.py)
    # ------------------------------------------------------------------
    def reset(
        self,
        seed: Optional[int] = None,
        face_up: Optional[str] = None,
        pick_xy: Optional[Tuple[float, float]] = None,
        pick_yaw_deg: Optional[float] = None,
        dr_strength: Optional[float] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        s_dr = self.dr_cfg.strength if dr_strength is None else float(dr_strength)

        if face_up is None:
            self.start_face = "-Z" if self.rng.random() < 0.5 else "+Z"
        else:
            self.start_face = face_up

        if pick_xy is None:
            px = float(self.rng.uniform(*self.sim_cfg.pickup_x_range))
            py = float(self.rng.uniform(*self.sim_cfg.pickup_y_range))
        else:
            px, py = float(pick_xy[0]), float(pick_xy[1])

        if pick_yaw_deg is None:
            yr = (
                self.sim_cfg.pickup_yaw_minus_z_deg
                if self.start_face == "-Z"
                else self.sim_cfg.pickup_yaw_plus_z_deg
            )
            yaw_deg = float(self.rng.uniform(yr[0], yr[1]))
        else:
            yaw_deg = float(pick_yaw_deg)

        self.ep_place_center = np.array(self.sim_cfg.place_center, dtype=np.float64)

        # Apply Visual & Physical DR in-place
        self._apply_domain_randomization(s_dr)

        # Reset PiPER arm to home pose (with minor DR jitter)
        q0 = np.array(self.sim_cfg.q_home, dtype=np.float64)
        if s_dr > 0.0:
            q0 = np.clip(q0 + self.rng.uniform(-0.04 * s_dr, 0.04 * s_dr, size=6), self.arm_ll, self.arm_ul)

        q_full = np.zeros((1, self.n_dofs), dtype=np.float32)
        q_full[0, self.arm_dof_ids] = q0.astype(np.float32)
        q_full[0, self.j7_dof_id] = float(self.sim_cfg.open_half)
        q_full[0, self.j8_dof_id] = float(-self.sim_cfg.open_half)
        zeros_dof = np.zeros((1, self.n_dofs), dtype=np.float32)

        self.arm_view.set_dof_positions(q_full, self._idx0)
        self.arm_view.set_dof_velocities(zeros_dof, self._idx0)
        self.arm_view.set_dof_position_targets(q_full, self._idx0)
        self.arm_view.set_dof_velocity_targets(zeros_dof, self._idx0)

        self.prev_q_cmd = q0.copy()
        self.prev_grip_cmd = 1.0
        self.delayed_action = None

        # Reset Bracket pose & zero velocities via RigidBodyView
        euler = [0.0, 0.0, math.radians(yaw_deg)] if self.start_face == "+Z" else [math.pi, 0.0, math.radians(yaw_deg)]
        R0 = Rotation.from_euler("xyz", euler).as_matrix()
        q_xyzw = Rotation.from_matrix(R0).as_quat()  # [x, y, z, w] matching PhysX tensor convention
        z0 = 0.032 if self.start_face == "+Z" else 0.007
        pose_b = np.array([[px, py, z0, q_xyzw[0], q_xyzw[1], q_xyzw[2], q_xyzw[3]]], dtype=np.float32)
        self.bracket_view.set_transforms(pose_b, self._idx0)
        self.bracket_view.set_velocities(np.zeros((1, 6), dtype=np.float32), self._idx0)

        # Settle bracket cleanly onto table (180 PhysX steps = 0.75 s at 240 Hz)
        self._substep_contacts.clear()
        for k in range(180):
            if k == 179:
                self._substep_contacts.clear()
            self._send_targets(q0, self.sim_cfg.open_half)
            self._phys_step_once()

        self._parse_contacts()
        self.step_count = 0
        self.ever_lifted = False
        self.ever_flipped_up = self.start_face == "+Z"
        self.had_dropped = False
        self.table_hit_count = 0

        # Warm RTX render after scene/lighting/camera DR change (use +1 extra tick on reset for clean GI)
        self._sync_and_render(ticks=max(self.render_ticks + 1, 3))

        obs = self.get_obs(add_noise=(s_dr > 0.0), render_sync=False)
        info = self.get_info()
        info["start_face"] = self.start_face
        info["init_pick_xy"] = (px, py)
        info["init_pick_yaw_deg"] = yaw_deg
        return obs, info

    def _parse_contacts(self):
        """Extract finger-bracket contact forces and moving-link table hits from PhysX contact report."""
        f_l7 = 0.0
        f_l8 = 0.0
        tbl_hits = 0
        for (p0, p1), force_n in self._substep_contacts.items():
            # Bracket-finger contacts
            if "/World/Bracket" in (p0, p1):
                other = p1 if p0 == "/World/Bracket" else p0
                if other.endswith("/link7"):
                    f_l7 = max(f_l7, force_n)
                elif other.endswith("/link8"):
                    f_l8 = max(f_l8, force_n)
            # Table-robot moving-link contacts (exclude link0 base!)
            if "/World/Workshop/TableCol" in (p0, p1):
                other = p1 if p0 == "/World/Workshop/TableCol" else p0
                if other.startswith("/World/PiPER/") and not other.endswith("/link0") and force_n > 1.5:
                    tbl_hits += 1
        self._last_f_l7 = float(f_l7)
        self._last_f_l8 = float(f_l8)
        self._last_table_hits = int(tbl_hits)

    def step(
        self,
        q_target: np.ndarray,
        grip_cmd_01: float,
        add_noise: bool = True,
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        """Execute 1 control step at 10 Hz (= 24 PhysX substeps at 240 Hz)."""
        q_cmd = np.clip(np.asarray(q_target, dtype=np.float64), self.arm_ll, self.arm_ul)
        g_cmd = float(np.clip(grip_cmd_01, 0.0, 1.0))

        # Optional 1-step random actuator latency under DR
        if add_noise and self.dr_cfg.enabled and self.dr_cfg.strength > 0.0:
            if self.delayed_action is not None:
                q_exec, g_exec = self.delayed_action
                self.delayed_action = None
            elif self.rng.random() < self.dr_cfg.action_delay_prob * min(self.dr_cfg.strength, 1.0):
                self.delayed_action = (q_cmd.copy(), g_cmd)
                q_exec, g_exec = self.prev_q_cmd.copy(), self.prev_grip_cmd
            else:
                q_exec, g_exec = q_cmd, g_cmd
        else:
            q_exec, g_exec = q_cmd, g_cmd

        q_start = self.prev_q_cmd.copy()
        g_start = self.prev_grip_cmd
        dt_ctrl = float(self.substeps) * self.dt
        vel6 = (q_exec - q_start) / dt_ctrl
        g_vel = (g_exec - g_start) * self.sim_cfg.open_half / dt_ctrl

        # Track contacts over the last 4 substeps so instantaneous steady-state pinch is cleanly captured
        self._substep_contacts.clear()
        for s in range(1, self.substeps + 1):
            if s == self.substeps - 3:
                self._substep_contacts.clear()
            alpha = s / float(self.substeps)
            q_sub = (1.0 - alpha) * q_start + alpha * q_exec
            g_sub = (1.0 - alpha) * g_start + alpha * g_exec
            self._send_targets(q_sub, g_sub * self.sim_cfg.open_half, vel6=vel6, grip_vel=g_vel)
            self._phys_step_once()

        self._parse_contacts()
        self.prev_q_cmd = q_exec.copy()
        self.prev_grip_cmd = g_exec
        self.step_count += 1

        self._sync_and_render()
        info = self.get_info()
        obs = self.get_obs(add_noise=add_noise and self.dr_cfg.enabled and self.dr_cfg.strength > 0.0, render_sync=False)
        reward = float(info["progress"])
        terminated = bool(info["success"])
        truncated = self.step_count >= self.sim_cfg.max_episode_steps
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # State, Observations, Rendering & Ground-Truth Metrics
    # ------------------------------------------------------------------
    def get_arm_state(self) -> Tuple[np.ndarray, np.ndarray, float]:
        pos = self.arm_view.get_dof_positions()[0]
        vel = self.arm_view.get_dof_velocities()[0]
        q = np.asarray(pos[self.arm_dof_ids], dtype=np.float64)
        qd = np.asarray(vel[self.arm_dof_ids], dtype=np.float64)
        j7 = float(pos[self.j7_dof_id])
        j8 = float(pos[self.j8_dof_id])
        grip_norm = float(np.clip((j7 - j8) / (2.0 * self.sim_cfg.open_half), 0.0, 1.4))
        return q, qd, grip_norm

    def get_tcp_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        q, _, _ = self.get_arm_state()
        return self.ik.fk_tcp(q)

    def get_bracket_pose(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        tf = self.bracket_view.get_transforms()[0]
        orig_w = np.asarray(tf[:3], dtype=np.float64)
        q_xyzw = np.asarray(tf[3:7], dtype=np.float64)
        R = Rotation.from_quat(q_xyzw).as_matrix()
        com_w = orig_w + R @ self.com_local
        return orig_w, R, com_w

    def get_bracket_velocity(self) -> Tuple[np.ndarray, np.ndarray]:
        vel = self.bracket_view.get_velocities()[0]
        return np.asarray(vel[:3], dtype=np.float64), np.asarray(vel[3:6], dtype=np.float64)

    def get_proprio(self, add_noise: bool = False) -> np.ndarray:
        q, qd, grip_norm = self.get_arm_state()
        tcp, R6 = self.ik.fk_tcp(q)
        if add_noise:
            s = self.dr_cfg.strength
            q = q + self.ep_q_bias + self.rng.normal(0.0, self.dr_cfg.proprio_q_noise_std * s, size=6)
            qd = qd + self.rng.normal(0.0, self.dr_cfg.proprio_qd_noise_std * s, size=6)
        return np.concatenate(
            [
                q.astype(np.float32),
                qd.astype(np.float32),
                np.array([grip_norm], dtype=np.float32),
                tcp.astype(np.float32),
                rotmat_to_rot6d(R6),
            ]
        )

    def render_dual_views(self, render_sync: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        if render_sync:
            self._sync_and_render()
        return self.cam_ov.read_rgb(), self.cam_wr.read_rgb()

    def render_overview(self, width: int = 480, height: int = 360) -> np.ndarray:
        if self.cam_overview is None:
            self.cam_overview = _RTXCamera("/World/CamOverview", width, height)
            self._sync_and_render(ticks=max(self.render_ticks + 1, 3))
        return self.cam_overview.read_rgb()

    def get_obs(self, add_noise: bool = False, render_sync: bool = False) -> Dict[str, np.ndarray]:
        top_rgb, wrist_rgb = self.render_dual_views(render_sync=render_sync)
        proprio = self.get_proprio(add_noise=add_noise)
        return {"top_rgb": top_rgb, "wrist_rgb": wrist_rgb, "proprio": proprio}

    def get_info(self) -> Dict[str, Any]:
        orig, R_b, com_w = self.get_bracket_pose()
        lin_v, ang_v = self.get_bracket_velocity()
        speed_lin = float(np.linalg.norm(lin_v))
        speed_ang = float(np.linalg.norm(ang_v))
        tcp, _ = self.get_tcp_pose()
        _, _, grip_norm = self.get_arm_state()

        coated_cos = float(R_b[2, 2])
        coated_up = coated_cos >= self.sim_cfg.success_coated_up_cos

        dist_place = float(np.linalg.norm(com_w[:2] - self.ep_place_center))
        in_place_zone = dist_place <= self.sim_cfg.success_place_radius

        f_l7 = self._last_f_l7
        f_l8 = self._last_f_l8
        # Primary PhysX contact check + geometric fallback if PhysX impulse report is filtered at steady-state
        b4_world = orig + R_b @ np.array(self.sim_cfg.grasp_b4r_minus_z, dtype=np.float64)
        d_grasp = float(np.linalg.norm(tcp - b4_world))
        grasped_contact = (f_l7 > 1.0 and f_l8 > 1.0)
        grasped_geom = (d_grasp < 0.032 and 0.05 < grip_norm < 0.45 and com_w[2] > 0.045)
        grasped = bool(grasped_contact or grasped_geom)
        any_grip_contact = bool((f_l7 > 0.1 or f_l8 > 0.1) or grasped_geom)

        tbl_hits = self._last_table_hits
        if tbl_hits > 0:
            self.table_hit_count += 1

        if com_w[2] > 0.12 and (grasped or d_grasp < 0.045):
            self.ever_lifted = True
        if self.ever_lifted and coated_cos > 0.70:
            self.ever_flipped_up = True

        if self.ever_lifted and com_w[2] < 0.05 and (not in_place_zone) and (not any_grip_contact):
            self.had_dropped = True

        out_of_bounds = bool(
            com_w[2] < -0.05 or abs(com_w[0] - 0.42) > 0.36 or abs(com_w[1]) > 0.44
        )

        settled = (
            com_w[2] <= self.sim_cfg.success_max_com_z
            and speed_lin < 0.06
            and speed_ang < 0.35
            and (not any_grip_contact)
            and grip_norm > 0.55
        )

        success = bool(self.ever_lifted and coated_up and in_place_zone and settled)
        wrong_side_placed = bool(self.ever_lifted and in_place_zone and settled and (coated_cos < -0.5))
        fail_now = bool(out_of_bounds or self.had_dropped or wrong_side_placed or tbl_hits > 0)

        p_reach = 0.20 * math.exp(-5.0 * d_grasp)
        p_grasp = 0.15 if (grasped or self.ever_lifted) else 0.0
        p_lift = (
            0.15 * float(np.clip((com_w[2] - 0.025) / 0.16, 0.0, 1.0))
            if not (in_place_zone and settled)
            else 0.15
        )
        p_orient = 0.20 * float(np.clip((coated_cos + 1.0) * 0.5, 0.0, 1.0)) if self.ever_lifted else 0.0
        p_move = 0.20 * float(np.clip(1.0 - dist_place / 0.42, 0.0, 1.0)) if self.ever_lifted else 0.0
        p_done = 0.10 if success else 0.0
        progress = 1.0 if success else float(np.clip(p_reach + p_grasp + p_lift + p_orient + p_move + p_done, 0.0, 0.95))

        return {
            "step": self.step_count,
            "start_face": self.start_face,
            "coated_cos": coated_cos,
            "coated_up": coated_up,
            "tilt_deg": float(math.degrees(math.acos(np.clip(coated_cos, -1.0, 1.0)))),
            "com_w": com_w.copy(),
            "dist_place": dist_place,
            "in_place_zone": in_place_zone,
            "grasped": grasped,
            "ever_lifted": self.ever_lifted,
            "settled": settled,
            "success": success,
            "fail_now": fail_now,
            "wrong_side_placed": wrong_side_placed,
            "out_of_bounds": out_of_bounds,
            "table_hits": tbl_hits,
            "progress": progress,
            "f_fingers": (float(f_l7), float(f_l8)),
        }

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self.carb_settings.set_bool("/app/player/playSimulations", True)
        except Exception:
            pass
        self._contact_sub = None
        self.arm_view = None
        self.bracket_view = None
        self.tensors = None
        try:
            self.timeline.stop()
        except Exception:
            pass
        for cam in (self.cam_ov, self.cam_wr, self.cam_overview):
            if cam is not None:
                cam.close()
        try:
            self.app.update()
        except Exception:
            pass
