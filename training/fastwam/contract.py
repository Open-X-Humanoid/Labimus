"""Frozen native-joint and temporal contracts; no simulator dependencies."""
H3 = {'109','106a','106b','106d','106long'}
TASKS = {
 '101a':('tianyi2_101_A_random3cm_atomic_qc20261021_v1',4760),
 '101d':('tianyi2_101_D_atomic_standalone_qc20261016_v1',3623),
 '109':('tianyi2_109_stirrer',9963),
 '108a':('tianyi2_108_A_atomic_standalone_qc20261021_v1',5760),
 '103a':('tianyi2_103_A_atomic_standalone_qc20261023_v1',4171),
 '106a':('tianyi2_106_A_from_ABCD_qc20261019_v1',6728),
 '101b':('tianyi2_101_B_atomic_standalone_qc20261020_v1',8985),
 '106d':('tianyi2_106_D_atomic_standalone_qc20261023_v1',5616),
 '106b':('tianyi2_106_B_atomic_standalone_qc20261022_v1',11372),
 '101long':('tianyi2_101_ABCDE_concat_qc20261020_v1',36392),
 '106long':('tianyi2_106_ABCD_concat_exploratory_qc20261016_v1',40517),
 '108long':('tianyi2_108_fullflow_qc20261020_v1',17503),
}

def check_dimensions(task, dim):
    expected = 56 if task in H3 else 26
    if task not in TASKS or dim != expected:
        raise ValueError((task,dim,expected))

def window_indices(start, length, boundaries):
    """Boundary index denotes last action/state before a posthoc segment jump."""
    if not 0 <= start < length or any(not 0 <= b < length-1 for b in boundaries):
        raise ValueError('Invalid temporal identity')
    if list(boundaries) != sorted(set(boundaries)):
        raise ValueError('Unsorted/duplicate boundaries')
    end = next((b for b in boundaries if b >= start), length-1)
    actions = [min(start+i,length-1) for i in range(32)]
    action_pad = [start+i >= length for i in range(32)]
    video = [min(start+4*i,end) for i in range(9)]
    video_pad = [start+4*i > end for i in range(9)]
    return actions, action_pad, video, video_pad
