"""Opt-in analytic MPC revision, loading only its own verified parent fork."""
from scripts import serve_stage3_comparison as base
from rgbnav import stage3_control
from rgbnav.stage3_fast_mpc import AnalyticStage3Tracker

stage3_control.Stage3Tracker=AnalyticStage3Tracker


class FastService(base.Service):
    def __init__(self,config,folder,device):
        super().__init__(config,folder,device)
        self.checkpoint_state=(folder/'controller_stage3_checkpoint.pkl').read_bytes()


if __name__=='__main__':
    base.Service=FastService
    base.main()
