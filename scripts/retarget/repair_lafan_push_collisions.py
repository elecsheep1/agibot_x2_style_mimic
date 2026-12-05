"""Small, temporally regularized geometric corrections to a saved X2 trajectory.
No physics simulation. Keeps root orientation fixed; preserves the input file.
"""
import sys
sys.path.insert(0,"/home/panda/robotics_ws/retarget/UMR/scripts")
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import mujoco
import clarabel
from smpl_surface_retarget_common import collision_relative_jacobian


def repair(source, output, exclusions, max_iterations=60, clearance_pairs=()):
    if output.exists():
        raise FileExistsError(output)
    with np.load(source, allow_pickle=True) as z:
        payload = {k: z[k].copy() for k in z.files}
    original = np.asarray(payload['qpos'], dtype=float)
    q = original.copy()
    model = mujoco.MjModel.from_xml_path(str(payload['robot_xml'].item()))
    data = mujoco.MjData(model)
    meta = json.loads(exclusions.read_text())
    blocked = {tuple(sorted(p)) for key in ('adjacent_pairs', 'filtered_pairs') for p in meta[key]}
    def name(b):
        n = model.body(int(b)).name
        return 'base_link' if n == 'pelvis' else n
    geoms = [i for i in range(model.ngeom) if model.geom_bodyid[i] and
             (model.geom_contype[i] or model.geom_conaffinity[i])]
    pairs = [(a,b) for a,b in itertools.combinations(geoms,2)
             if model.geom_bodyid[a] != model.geom_bodyid[b] and
             tuple(sorted((name(model.geom_bodyid[a]),name(model.geom_bodyid[b])))) not in blocked]
    verts = {}
    for i in geoms:
        if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
            mi = model.geom_dataid[i]; start = model.mesh_vertadr[mi]
            verts[i] = model.mesh_vert[start:start+model.mesh_vertnum[mi]].copy()
    dofs = np.r_[0:3, 6:model.nv]
    addresses = np.r_[0:3, 7:model.nq]
    width = len(dofs); frames = len(q); size = frames * width
    lo = np.full(width, -np.inf); hi = np.full(width, np.inf)
    for j in range(1,model.njnt):
        col = int(model.jnt_dofadr[j]) - 3
        if model.jnt_limited[j]: lo[col],hi[col] = model.jnt_range[j]
        n = model.joint(j).name
        if n == 'left_hip_roll_joint': lo[col] = max(lo[col],0.)
        if n == 'right_hip_roll_joint': hi[col] = min(hi[col],0.)
    weights = np.r_[np.full(3,100.),np.ones(width-3)]
    difference = sp.diags([-np.ones(frames-1),np.ones(frames-1)],[0,1],shape=(frames-1,frames))
    second = sp.diags([np.ones(frames-2),-2*np.ones(frames-2),np.ones(frames-2)],[0,1,2],shape=(frames-2,frames))
    metric = sp.diags(weights)
    P = (sp.kron(sp.eye(frames),metric) +
         5*sp.kron(difference.T@difference,metric) +
         100*sp.kron(second.T@second,metric)).tocsc()
    P = sp.triu(P,format='csc')
    settings = clarabel.DefaultSettings(); settings.verbose = False
    history=[]
    for iteration in range(max_iterations):
        rows=[]; cols=[]; values=[]; rhs=[]
        worst_ground=float("inf"); worst_self=0.; self_violation=0.
        def add(frame, jac, distance, margin):
            r=len(rhs); nz=np.flatnonzero(np.abs(jac[dofs])>1e-12)
            rows.extend([r]*len(nz)); cols.extend((frame*width+nz).tolist())
            values.extend((-jac[dofs][nz]).tolist()); rhs.append(max(distance-margin, -0.005))
        for f,pose in enumerate(q):
            data.qpos[:]=pose; mujoco.mj_forward(model,data)
            bounds={}
            for i in geoms:
                R=data.geom_xmat[i].reshape(3,3); pos=data.geom_xpos[i]; sz=model.geom_size[i]
                if i in verts:
                    world=verts[i]@R.T+pos; lower=world.min(0); upper=world.max(0)
                    point=world[np.argmin(world[:,2])]
                elif model.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE:
                    lower=pos-sz[0]; upper=pos+sz[0]; point=pos-np.array([0,0,sz[0]])
                elif model.geom_type[i] == mujoco.mjtGeom.mjGEOM_CYLINDER:
                    extent=np.sqrt(R[:,0]**2+R[:,1]**2)*sz[0]+abs(R[:,2])*sz[1]
                    lower=pos-extent; upper=pos+extent
                    local=np.zeros(3); zrow=R[2]; norm=np.linalg.norm(zrow[:2])
                    if norm>1e-12: local[:2]=-sz[0]*zrow[:2]/norm
                    local[2]=-sz[1]*np.sign(zrow[2]); point=R@local+pos
                else: raise ValueError('Unsupported collision geometry')
                bounds[i]=(lower,upper)
                height=float(point[2])-float(np.asarray(payload['ground_z']).reshape(-1)[0])
                worst_ground=min(worst_ground,height)
                if height < .025:
                    jac=np.zeros((3,model.nv)); mujoco.mj_jac(model,data,jac,None,point,int(model.geom_bodyid[i]))
                    add(f,jac[2],height,.002)
            for a,b in pairs:
                al,ah=bounds[a]; bl,bh=bounds[b]
                if np.any(np.maximum(al,bl)-np.minimum(ah,bh)>.015): continue
                points=np.zeros(6)
                distance=mujoco.mj_geomDistance(model,data,a,b,.015,points)
                worst_self=min(worst_self,float(distance))
                margin = .001 if tuple(sorted((name(model.geom_bodyid[a]), name(model.geom_bodyid[b])))) in clearance_pairs else 0.
                self_violation=max(self_violation,margin-float(distance))
                if distance < .012:
                    jac=collision_relative_jacobian(model,data,a,b,['']*model.ngeom,points,distance)
                    add(f,jac,distance,margin)
        record={'iteration':iteration,'min_ground_m':worst_ground,'min_self_distance_m':worst_self}
        history.append(record); print(record,flush=True)
        if worst_ground>=.0018 and self_violation<=.00005: break
        A=sp.coo_matrix((values,(rows,cols)),shape=(len(rhs),size)).tocsc()
        correction=(q[:,addresses]-original[:,addresses]).reshape(-1)
        bound=np.tile(np.r_[np.full(3,.03),np.full(width-3,.25)],frames)
        total_bound=np.tile(np.r_[np.full(3,.12),np.full(width-3,.70)],frames)
        lower=np.maximum.reduce([-bound,np.tile(lo,frames)-q[:,addresses].reshape(-1),-total_bound-correction])
        upper=np.minimum.reduce([bound,np.tile(hi,frames)-q[:,addresses].reshape(-1),total_bound-correction])
        A=sp.vstack([A,sp.eye(size),-sp.eye(size)],format='csc')
        b=np.r_[rhs,upper,-lower]
        finite=np.isfinite(b); A=A[finite].tocsc(); b=b[finite]
        # The same quadratic penalizes total corrections and their time derivatives.
        fullP=P+P.T-sp.diags(P.diagonal())
        solver=clarabel.DefaultSolver(P,np.asarray(fullP@correction).ravel(),A,b,[clarabel.NonnegativeConeT(len(b))],settings)
        result=solver.solve()
        if str(result.status) not in ('Solved','AlmostSolved'):
            raise RuntimeError(f'Correction QP failed: {result.status}')
        delta=np.asarray(result.x).reshape(frames,width)
        q[:,addresses]+=delta
    else:
        raise RuntimeError('Geometry did not converge; no output saved')
    payload['qpos']=q.astype(np.float32)
    payload['repair_method']=np.array('temporally_regularized_geometric_projection_v1')
    payload['repair_source']=np.array(str(source.resolve()))
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,**payload)
    report={'source':str(source),'output':str(output),'history':history,
            'max_joint_correction_rad':float(np.abs(q[:,7:]-original[:,7:]).max()),
            'max_root_translation_correction_m':float(np.linalg.norm(q[:,:3]-original[:,:3],axis=1).max()),
            'status':'geometric_candidate_not_dynamics_validated'}
    output.with_suffix('.repair.json').write_text(json.dumps(report,indent=2)+'\n')
    print('SAVED',output,report,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--exclusions',type=Path,default=Path('/home/panda/robotics_ws/retarget/UMR/data/validation/x2_collision_exclusions.json'),help='Actual USD adjacent_pairs and filtered_pairs JSON')
    parser.add_argument('--clearance-pair',nargs=2,action='append',default=[],help='Body pair requiring 1 mm clearance')
    args=parser.parse_args()
    repair(args.input,args.output,args.exclusions,clearance_pairs={tuple(sorted(p)) for p in args.clearance_pair})
