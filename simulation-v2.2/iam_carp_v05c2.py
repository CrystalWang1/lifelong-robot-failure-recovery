"""Geometry diagnosis and early rejection of invariant payload overlap."""
import numpy as np
import iam_carp_v05c as c
from iam_carp_v05 import v4, main


def overlap_pairs(target, half, neighbors, aabb, broad, narrow):
    return [cid for cid,(pose,h) in neighbors.items()
            if broad(*aabb(target,half), *aabb(pose,h), margin=-0.002)
            and narrow(target,half,pose,h,margin=-0.004)]


def diagnose(ctrl,cid):
    from mission.arm_safety import obb_aabb, aabb_overlap, obb_overlap, box_T
    from mission.frames import quat_to_R
    pos,quat=ctrl.backend.cell_pose(cid)
    target=box_T(pos,quat_to_R(quat))
    neighbors=ctrl.filter.cell_boxes(skip=cid)
    hits=overlap_pairs(target,ctrl.filter.cell_half,neighbors,obb_aabb,aabb_overlap,obb_overlap)
    distances={str(k):round(float(np.linalg.norm(target[:3,3]-t[:3,3]))*1000,2) for k,(t,h) in neighbors.items()}
    print(f'[CARP GEOMETRY] cell={cid} neighbor_center_distances_mm={distances} existing_overlap={hits}',flush=True)
    return hits


def install(*args,**kwargs):
    # Wrap the uninstrumented pick before V04 captures it. All original
    # runtime checks and V05C attachment checks remain active.
    from mission.transfer import MobileTransfer, TransferError
    old_pick=MobileTransfer.pick
    def guarded_pick(ctrl,cid):
        if not ctrl.filter.enabled:
            raise RuntimeError('CARP requires collision filter')
        hits=diagnose(ctrl,cid)
        if hits:
            print('[CARP GEOMETRY] SAFE_STOP: existing payload overlap; approach variants cannot change object pose',flush=True)
            # Planning is deliberately not a recoverable grasp exception:
            # the existing library has no validated obstacle relocation skill.
            raise TransferError('planning',f'Existing payload overlap with cells {hits}; no validated separation skill')
        return old_pick(ctrl,cid)
    MobileTransfer.pick=guarded_pick
    c.install(*args,**kwargs)

if __name__=='__main__':
    v4.install=install
    main()
