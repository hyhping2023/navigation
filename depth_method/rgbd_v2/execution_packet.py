"""Execution fields only; never renew source time or manufacture a proof."""
FIELDS=('epoch','clock_id','observation_sequence','geometry_epoch','map_revision',
        'observation_wall_monotonic_s','decision_wall_monotonic_s','observation_time_s',
        'valid_for_s','command_vw','receiver_applied_vw','all_early_brakes_certified',
        'stage','method_revision','policy_revision','lidar_used','oracle_used','source_clock_domain')


def execution_packet(packet):
    # Missing or invalid fields remain missing/invalid and are rejected by the
    # original receiver. Diagnostics are not part of its admission predicate.
    return {name:packet[name] for name in FIELDS if name in packet}


class ExecutionRelay:
    """Relay already-certified current commands, without waiting for reports."""
    def __init__(self,worker):
        self.worker=worker;self.receipts={};self.relayed=0

    def tick(self,control):
        snapshot=control.snapshot
        if snapshot is not None and snapshot.get('offer_sequence') is not None:
            sequence=snapshot['offer_sequence']
            self.receipts[sequence]=dict(accepted=snapshot['offer_accepted'],reason=snapshot['offer_reason'],
                admission_wall_s=snapshot['offer_wall_s'],control_applied_vw=snapshot['applied_vw'])
            while len(self.receipts)>64:self.receipts.pop(next(iter(self.receipts)))
        packet=self.worker.poll_execution()
        if packet is not None:
            result=control.offer_nowait(packet);self.relayed+=1
            if result['accepted'] is False:self.receipts[packet['observation_sequence']]=result
        while len(self.receipts)>64:self.receipts.pop(next(iter(self.receipts)))

    def receipt(self,sequence):return self.receipts.get(sequence)
