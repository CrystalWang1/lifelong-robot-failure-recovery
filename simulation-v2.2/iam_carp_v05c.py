"""V0.5C: pre-attachment payload and sampled vertical extraction checks."""
import numpy as np
import iam_carp_v05 as v5


def preflight(ctrl, cid):
    from mission.frames import inv_T, make_T, quat_to_R
    q = np.asarray(ctrl.backend.arm_q()).copy()
    pos, quat = ctrl.backend.cell_pose(cid)
    tcp = ctrl.T_world_tcp()
    rel = inv_T(tcp) @ make_T(quat_to_R(quat), pos)
    # Check the exact attachment transform used by IAM, without attaching.
    hits = ctrl.filter.hits(q, cid, rel)
    if hits:
        return False, 'initial attachment', hits
    start = tcp[:3, 3].copy()
    # Match the pick height captured at the actual lift approach.
    end = np.array([*start[:2], ctrl._carp_lift_height])
    base_inv = inv_T(ctrl.base.T_world_ur5())
    count = max(1, int(np.ceil(np.linalg.norm(end-start)/0.01)))
    for i, point in enumerate(np.linspace(start, end, count+1)[1:], 1):
        res = ctrl.kin.ik_ex(base_inv @ make_T(ctrl.R_tool_world(), point), q)
        if not ctrl._acceptable(res):
            return False, f'extraction IK sample {i}/{count}', []
        for sample in np.linspace(q, res.q, 5)[1:]:
            hits = ctrl.filter.hits(sample, cid, rel)
            if hits:
                return False, f'extraction sample {i}/{count}', hits
        q = res.q
    return True, 'sampled vertical extraction', []


def install(*args, **kwargs):
    original_install(*args, **kwargs)
    from mission.transfer import MobileTransfer, TransferError
    old_attach, old_move, old_place = MobileTransfer.attach, MobileTransfer.move, MobileTransfer.place
    def move(ctrl, target, label, direct=False):
        if label.startswith('above Cell '):
            ctrl._carp_lift_height = float(target[2])
        return old_move(ctrl, target, label, direct=direct)
    def attach(ctrl, cid):
        if not ctrl.filter.enabled:
            raise RuntimeError('CARP requires collision filter')
        pos = np.asarray(ctrl.backend.cell_pose(cid)[0])
        if np.linalg.norm(ctrl.tcp()-pos-[0,0,ctrl.GRASP_DZ]) > ctrl.GRASP_CHECK_M:
            return old_attach(ctrl,cid)  # original grasp refusal, no attachment
        if not hasattr(ctrl, '_carp_lift_height'):
            raise TransferError('planning','Missing extraction height; attachment refused')
        ok, stage, hits = preflight(ctrl,cid)
        print(f'[CARP PAYLOAD] {stage}: {"PASS" if ok else "REJECT"} {hits}',flush=True)
        if not ok:
            raise TransferError('grasp', f'Payload preflight rejected: {stage}: {hits}')
        return old_attach(ctrl,cid)
    def place(ctrl,cid,destination):
        if ctrl._carp_session.args.mode != 'fixed':
            return old_place(ctrl,cid,destination)
        if not ctrl.filter.enabled:
            raise RuntimeError('CARP requires collision filter')
        mapping=ctrl.target_map
        target=np.asarray(destination,dtype=float)+[0,0,ctrl.GRASP_DZ]
        print(f'[CARP PLACE] Docking compensation: {np.linalg.norm(target-mapping(target))*1000:.2f} mm',flush=True)
        try:
            ctrl.target_map=lambda p:np.asarray(p,dtype=float)
            result=old_place(ctrl,cid,destination)
            print('[CARP PLACE] Placement verified:',result['pass'],flush=True)
            return result
        finally:
            ctrl.target_map=mapping
    MobileTransfer.move=move
    MobileTransfer.attach=attach
    MobileTransfer.place=place

original_install=v5.v4.install
if __name__=='__main__':
    v5.v4.install=install
    v5.main()
