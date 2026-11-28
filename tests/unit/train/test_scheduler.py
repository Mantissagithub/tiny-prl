import pytest
import torch
from torch.distributed.checkpoint import load, save
from torch.optim.lr_scheduler import MultiStepLR

from prime_rl.configs.trainer import MultiStepSchedulerConfig
from prime_rl.trainer.scheduler import setup_scheduler


def test_multistep_scheduler_can_resave_a_resumed_checkpoint(tmp_path):
    parameter = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.AdamW([parameter], lr=1e-3)
    legacy_scheduler = MultiStepLR(optimizer, milestones=[2, 4], gamma=0.5)
    for _ in range(2):
        optimizer.step()
        legacy_scheduler.step()
    save({"scheduler": legacy_scheduler.state_dict()}, checkpoint_id=tmp_path / "legacy")

    config = MultiStepSchedulerConfig(milestones=[2, 4])
    scheduler = setup_scheduler(optimizer, config, max_steps=3, lr=1e-3)
    loaded = {"scheduler": scheduler.state_dict()}
    load(loaded, checkpoint_id=tmp_path / "legacy")
    scheduler.load_state_dict(loaded["scheduler"])
    optimizer.param_groups[0]["lr"] = scheduler.get_last_lr()[0]

    optimizer.step()
    scheduler.step()
    assert scheduler.get_last_lr() == [pytest.approx(5e-4)]
    save({"scheduler": scheduler.state_dict()}, checkpoint_id=tmp_path / "resaved")

    resumed = {"scheduler": scheduler.state_dict()}
    load(resumed, checkpoint_id=tmp_path / "resaved")
    scheduler.load_state_dict(resumed["scheduler"])
    optimizer.step()
    scheduler.step()
    assert scheduler.get_last_lr() == [pytest.approx(2.5e-4)]
