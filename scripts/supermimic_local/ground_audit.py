"""读取真实刚体、源碰撞网格与 PhysX 烘焙凸包的离地距离。只读诊断。"""
import json
from pathlib import Path
import torch
import warp as wp
import omni.usd
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdUtils, PhysicsSchemaTools
from omni.physx import get_physx_cooking_interface, get_physx_simulation_interface
from omni.physx import get_physx_property_query_interface
from omni.physx.bindings._physx import PhysxPropertyQueryMode
from isaaclab_physx.physics import PhysxManager
from x2_style_mimic.utils.rotation import rotate_vector

NAMES = ('left_ankle_roll_link','right_ankle_roll_link','left_wrist_roll_link','right_wrist_roll_link')


def tensor(x):
    return x.torch if hasattr(x, 'torch') else wp.to_torch(x) if isinstance(x, wp.array) else x


class GroundAudit:
    def __init__(self, env, output):
        self.env, self.output = env, Path(output)
        self.robot = env.scene['robot']
        self.ids = [self.robot.body_names.index(n) for n in NAMES]
        self.old_step, self.old_reset = env.step, env.reset
        self.rows = []
        self.contact_events = []
        self.control_events = []
        self.path_cache = {}
        self.report_header_count = 0
        self.stage = omni.usd.get_context().get_stage()
        cache = UsdGeom.XformCache()
        source = self.stage.GetPrimAtPath('/World/envs/env_0/Robot')
        self.geometry, self.metadata, paths = [], [], []
        simview = PhysxManager.get_physics_sim_view()
        self.simview = simview
        self.kinematic_checks = []
        self.original_kinematic_update = simview.update_articulations_kinematic
        def checked_kinematic_update():
            before = tensor(self.robot.root_view.get_link_transforms()).clone()
            result = self.original_kinematic_update()
            after = tensor(self.robot.root_view.get_link_transforms()).clone()
            delta = (after[..., :3]-before[..., :3]).norm(dim=-1)
            if float(delta.max()) > 1e-5:
                flat = int(delta.argmax()); env_id=flat//len(self.robot.body_names);body_id=flat%len(self.robot.body_names)
                self.kinematic_checks.append(dict(step=len(self.rows)+1,env=env_id,body=self.robot.body_names[body_id],
                    max_position_change_m=float(delta.max()),before=before[env_id,body_id].cpu().tolist(),after=after[env_id,body_id].cpu().tolist()))
            return result
        simview.update_articulations_kinematic = checked_kinematic_update
        for name in NAMES:
            body = next(p for p in Usd.PrimRange(source) if p.GetName() == name and p.HasAPI(UsdPhysics.RigidBodyAPI))
            paths.extend(str(body.GetPath()).replace('/env_0/', f'/env_{i}/') for i in range(env.num_envs))
            inv = cache.GetLocalToWorldTransform(body).GetInverse()
            raw, cooked, shapes = [], [], []
            for mesh in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
                if not mesh.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                owner = mesh.GetParent()
                while owner and owner != body and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
                    owner = owner.GetParent()
                if owner != body:
                    continue
                transform = cache.GetLocalToWorldTransform(mesh)*inv
                if mesh.IsA(UsdGeom.Cube):
                    if not UsdPhysics.CollisionAPI(mesh).GetCollisionEnabledAttr().Get():continue
                    half=float(UsdGeom.Cube(mesh).GetSizeAttr().Get())/2
                    vertices=[(x,y,z) for x in (-half,half) for y in (-half,half) for z in (-half,half)]
                    cooked.extend(list(transform.Transform(Gf.Vec3d(*v))) for v in vertices)
                    shapes.append(dict(path=str(mesh.GetPath()),cook_status='analytic_box',cooked_vertices=8))
                    continue
                if not mesh.IsA(UsdGeom.Mesh):continue
                raw.extend(list(transform.Transform(Gf.Vec3d(*v))) for v in UsdGeom.Mesh(mesh).GetPointsAttr().Get())
                if not UsdPhysics.CollisionAPI(mesh).GetCollisionEnabledAttr().Get():continue
                result = {}
                def callback(status, convexes):
                    result['status'] = str(status)
                    result['vertices'] = [list(v) for convex in convexes for v in convex.vertices]
                get_physx_cooking_interface().request_convex_collision_representation(
                    stage_id=UsdUtils.StageCache.Get().Insert(self.stage).ToLongInt(),
                    collision_prim_id=PhysicsSchemaTools.sdfPathToInt(mesh.GetPath()),
                    run_asynchronously=False, on_result=callback)
                verts = result.get('vertices', [])
                cooked.extend(list(transform.Transform(Gf.Vec3d(*v))) for v in verts)
                shapes.append(dict(path=str(mesh.GetPath()),cook_status=result.get('status'),cooked_vertices=len(verts)))
            if not raw or not cooked:
                raise RuntimeError(f'无法读取 {name} 的源网格或烘焙凸包：{shapes}')
            from scipy.spatial import ConvexHull
            import numpy as np
            points = np.asarray(raw)
            points = points[ConvexHull(points).vertices]
            self.geometry.append((torch.tensor(points, device=env.device, dtype=torch.float32),
                                  torch.tensor(cooked, device=env.device, dtype=torch.float32)))
            info = dict(body=name,shapes=shapes,physics_shape_query=[])
            self.metadata.append(info)
            def collider_info(response, destination=info['physics_shape_query']):
                destination.append(dict(result=str(response.result),path=str(PhysicsSchemaTools.intToSdfPath(response.path_id)),
                    local_position=list(response.local_pos),local_rotation=list(response.local_rot),
                    aabb_local_min=list(response.aabb_local_min),aabb_local_max=list(response.aabb_local_max)))
            get_physx_property_query_interface().query_prim(
                stage_id=UsdUtils.StageCache.Get().Insert(self.stage).ToLongInt(),
                prim_id=PhysicsSchemaTools.sdfPathToInt(body.GetPath()),
                query_mode=PhysxPropertyQueryMode.QUERY_RIGID_BODY_WITH_COLLIDERS,
                collider_fn=collider_info)
        self.contact = simview.create_rigid_contact_view(paths)
        self.plane_paths = [str(p.GetPath()) for p in self.stage.Traverse() if '/ground/' in str(p.GetPath()) and p.HasAPI(UsdPhysics.CollisionAPI)]
        self.metadata.append(dict(ground_planes=self.plane_paths,sensor_names=list(self.contact.sensor_names)))
        filters = []
        for path in self.plane_paths:
            prim = self.stage.GetPrimAtPath(path)
            owner = prim
            while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
                owner = owner.GetParent()
            filters.append(str(owner.GetPath()) if owner else path)
        self.metadata.append(dict(ground_filter_paths=filters))
        self.ground_view = simview.create_rigid_contact_view(
            paths, filter_patterns=[filters for _ in paths], max_contact_data_count=4096)
        print(f'[地面接触接口] 平面={self.plane_paths}，sensor={self.ground_view.sensor_count}，filter={self.ground_view.filter_count}',flush=True)
        for index, name in enumerate(NAMES):
            view = simview.create_rigid_body_view(paths[index*env.num_envs])
            self.metadata[index]['contact_offsets_m'] = tensor(view.get_contact_offsets()).cpu().tolist()
            self.metadata[index]['rest_offsets_m'] = tensor(view.get_rest_offsets()).cpu().tolist()
        self.metadata.append(dict(physics_cfg=str(env.cfg.sim.physics)))
        # 此处为净接触力，包含地面和自碰撞，不能冒充地面专属力。
        self.metadata.append(dict(force_definition='最后物理子步的刚体净接触力，可能包含自碰撞'))
        self.subscription = get_physx_simulation_interface().subscribe_contact_report_events(self.on_contacts)
        self.alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    def on_contacts(self, headers, data):
        def path(identifier):
            if identifier not in self.path_cache:
                self.path_cache[identifier] = str(PhysicsSchemaTools.intToSdfPath(identifier))
            return self.path_cache[identifier]
        self.report_header_count += len(headers)
        for header in headers:
            actors = [path(header.actor0), path(header.actor1)]
            colliders = [path(header.collider0), path(header.collider1)]
            if not any('/ground/' in item or item.endswith('/ground') for item in actors+colliders):
                continue
            robot_path = next((a for a in actors if '/Robot/' in a and a.rsplit('/',1)[-1] in NAMES), None)
            if robot_path is None or header.num_contact_data == 0:
                continue
            env_id = int(robot_path.split('/env_')[1].split('/')[0])
            points = []
            for j in range(header.contact_data_offset, header.contact_data_offset+header.num_contact_data):
                c = data[j]
                points.append(dict(position=list(c.position),normal=list(c.normal),
                                   separation_m=float(c.separation),impulse_Ns=list(c.impulse)))
            event = dict(step=len(self.rows)+1,env=env_id,body=robot_path.rsplit('/',1)[-1],
                         actors=actors,colliders=colliders,points=points)
            self.control_events.append(event)
            self.contact_events.append(event)

    def reset(self, *args, **kwargs):
        result = self.old_reset(*args, **kwargs)
        self.alive.fill_(True)
        return result

    @torch.no_grad()
    def step(self, action):
        self.control_events = []
        result = self.old_step(action)
        report = get_physx_simulation_interface().get_contact_report()
        self.on_contacts(report[0], report[1])
        ground_force = tensor(self.ground_view.get_contact_force_matrix(dt=self.env.cfg.sim.dt)).clone()
        raw_contact_data = self.ground_view.get_contact_data(dt=self.env.cfg.sim.dt)
        counts, starts = [tensor(x).long() for x in raw_contact_data[-2:]]
        used = int(torch.where(counts > 0, starts+counts, 0).max())
        contact_data = [tensor(x)[:used].clone().cpu() for x in raw_contact_data[:4]]
        contact_data.extend([tensor(x).clone().cpu() for x in raw_contact_data[-2:]])
        valid = self.alive.clone()
        # 自动重置后的姿态不能当作终止前姿态。
        done = result[2] | result[3]
        valid &= ~done
        self.alive &= ~done
        actual = tensor(self.robot.data.body_link_pose_w)[:,self.ids].clone()
        forces = tensor(self.contact.get_net_contact_forces(dt=self.env.cfg.sim.dt)).reshape(4,self.env.num_envs,3).transpose(0,1)
        z = []
        for k,(raw,cooked) in enumerate(self.geometry):
            q = actual[:,k,3:].clone();q[:,:3]*=-1
            up = torch.zeros(self.env.num_envs,3,device=self.env.device);up[:,2]=1
            direction = rotate_vector(q,up)
            z.append(torch.stack([(direction@p.T).amin(-1)+actual[:,k,2] for p in (raw,cooked)],-1))
        self.rows.append(dict(valid=valid.cpu(),actual_poses=actual.cpu(),minimum_z=torch.stack(z,1).cpu(),net_force=forces.cpu(),ground_contacts=self.control_events.copy(),ground_force=ground_force.cpu(),ground_contact_data=contact_data))
        if len(self.rows)%100==0:
            print(f'[穿地检查] 已采样 {len(self.rows)} 控制步',flush=True)
        return result

    def __enter__(self):
        self.env.step,self.env.reset = self.step,self.reset
        return self

    def __exit__(self,*exc):
        self.env.step,self.env.reset = self.old_step,self.old_reset
        self.subscription = None
        self.simview.update_articulations_kinematic = self.original_kinematic_update
        if exc[0] is not None:
            return False
        self.output.mkdir(parents=True,exist_ok=True)
        self.metadata.append(dict(raw_contact_report_headers=self.report_header_count,ground_contact_events=len(self.contact_events)))
        torch.save(dict(metadata=self.metadata,samples=self.rows,names=NAMES,kinematic_checks=self.kinematic_checks),self.output/'ground_audit.pt')
        summaries=[]
        for k,name in enumerate(NAMES):
            candidates=[]
            for step,row in enumerate(self.rows):
                for env_id in row['valid'].nonzero().flatten().tolist():
                    raw,cooked=row['minimum_z'][env_id,k].tolist()
                    candidates.append(dict(step=step+1,env=env_id,source_min_z_m=raw,cooked_min_z_m=cooked,
                                           net_force_N=row['net_force'][env_id,k].tolist(),
                                           ground_contacts=[e for e in row.get('ground_contacts',[]) if e['env']==env_id and e['body']==name]))
            summaries.append(dict(body=name,worst_source=min(candidates,key=lambda r:r['source_min_z_m']),
                                  worst_cooked=min(candidates,key=lambda r:r['cooked_min_z_m'])))
        (self.output/'ground_audit.json').write_text(json.dumps(dict(metadata=self.metadata,summary=summaries),ensure_ascii=False,indent=2))
        (self.output/'kinematic_refresh_checks.json').write_text(json.dumps(self.kinematic_checks,ensure_ascii=False,indent=2))
        print(f'[动态姿态核对] 更新前后明显变化次数={len(self.kinematic_checks)}',flush=True)
        (self.output/'ground_contact_events.json').write_text(json.dumps(self.contact_events,ensure_ascii=False))
        print(f'[地面接触] 精确识别 {len(self.contact_events)} 个物理子步接触事件',flush=True)
        print('[穿地检查结果]',json.dumps(summaries,ensure_ascii=False),flush=True)
