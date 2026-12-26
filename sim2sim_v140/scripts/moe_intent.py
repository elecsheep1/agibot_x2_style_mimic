"""CPU inference only. No hardware I/O. Inputs in policy joint order."""
import numpy as np

class Policy:
    def __init__(self, infer, M):
        self.infer=infer
        ids=M['policy_indices']
        self.kp,self.kd,self.limit=[np.asarray(M[k])[ids] for k in ('kp','kd','effort_limits')]
        self.lo,self.hi=np.asarray(M['policy_position_limits']).T
        self.delta=np.asarray(M['policy_velocity_limits'])*1.5*0.02
        self.q0=np.asarray(M['policy_default_pos'])
        self.reset()

    def reset(self):
        self.history=None

    def step(self, omega, gravity, q, dq, command=(0.,0.,0.)):
        omega,gravity,q,dq,command=[np.asarray(v,dtype=float) for v in (omega,gravity,q,dq,command)]
        for v,n in zip((omega,gravity,q,dq,command),(3,3,29,29,3)):
            if v.shape!=(n,) or not np.isfinite(v).all():
                raise ValueError('Invalid input')
        if self.history is None:
            self.sent=q.clip(self.lo,self.hi)
            self.intent=self.sent.copy()
            self.feedback=(self.sent-self.q0)/.25
            self.prev_v=dq.copy()
        terms=[omega,gravity,q-self.q0,(dq+self.prev_v)*.5,self.feedback]
        if self.history is None:
            self.history=[np.tile(x,(5,1)) for x in terms]
        else:
            for h,x in zip(self.history,terms):
                h[:-1]=h[1:].copy()
                h[-1]=x
        obs=np.concatenate([h.ravel() for h in self.history]+[command]).astype('f')[None]
        raw=np.asarray(self.infer(obs),dtype=float).reshape(29)
        if not np.isfinite(raw).all():
            raise ValueError('Invalid output')
        lower=np.maximum(self.lo,self.sent-self.delta)
        upper=np.minimum(self.hi,self.sent+self.delta)
        intent=np.clip(self.q0+.25*raw,lower,upper)
        self.feedback=((self.intent+intent)*.5-self.q0)/.25
        self.intent=intent.copy()
        self.prev_v=dq.copy()
        # Project both wrist rolls onto torque interval, then onto position/slew
        # interval. Disjoint intervals return the closest legal endpoint.
        w=slice(-2,None)
        center=q[w]+self.kd[w]*dq[w]/self.kp[w]
        radius=1.0*self.limit[w]/self.kp[w]
        self.conflict=(center-radius>upper[w])|(center+radius<lower[w])
        self.sent=intent.copy()
        self.sent[w]=np.clip(np.clip(intent[w],center-radius,center+radius),lower[w],upper[w])
        return raw,self.sent.copy()
